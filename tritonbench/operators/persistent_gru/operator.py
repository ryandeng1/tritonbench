"""FlagGems persistent GRU update with and without TTIR store-to-load forwarding."""

from typing import Callable, Generator

import torch
import triton
from tritonbench.utils.env_utils import is_cuda
from tritonbench.utils.triton_op import (
    BenchmarkOperator,
    register_benchmark,
    register_x_val,
)

from .kernel import persistent_fp_gru_kernel

try:
    from triton.backends.nvidia.compiler import CUDAOptions
except ImportError:
    HAS_FORWARDING = False
else:
    HAS_FORWARDING = is_cuda() and hasattr(CUDAOptions, "enable_drf_forwarding")


# (batch, timesteps, hidden width). Include a partially masked 32-element tile.
SHAPES = ((32, 16, 32), (128, 128, 32), (512, 128, 32), (128, 128, 24))


def _inputs(batch, steps, hidden, dtype, device):
    if dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError("persistent_gru supports FP16, BF16 and FP32 activations")
    rng = torch.Generator().manual_seed(83003)

    def rand(*shape, dt=dtype):
        x = torch.randn(*shape, device="cpu", dtype=torch.float32, generator=rng)
        return (x * 0.17).to(device=device, dtype=dt)

    return (
        rand(steps, batch, 3 * hidden),
        rand(batch, hidden),
        rand(3 * hidden, hidden, dt=torch.float16),
        rand(3 * hidden, dt=torch.float32),
    )


def _provider(gates, hx, weight, bias, *, forwarding: bool) -> Callable:
    steps, batch, channels = gates.shape
    hidden = hx.shape[-1]
    if (
        min(steps, batch, hidden) <= 0
        or hidden > 256
        or channels != 3 * hidden
        or hx.shape != (batch, hidden)
        or weight.shape != (channels, hidden)
        or bias.shape != (channels,)
        or gates.numel() >= 2**31
        or not all(
            t.is_contiguous() and t.device == hx.device
            for t in (gates, hx, weight, bias)
        )
    ):
        raise ValueError("Expected contiguous dense GRU inputs on one device")
    if forwarding and not HAS_FORWARDING:
        raise RuntimeError("This Triton build lacks CUDA enable_drf_forwarding")
    options = {"enable_drf_forwarding": forwarding} if HAS_FORWARDING else {}

    # Match FlagGems' dense forward launch. Each program owns the entire
    # scratch row for one sequence and initializes it on every invocation.
    out = hx.new_empty((steps, batch, hidden))
    final_h = torch.empty_like(hx)
    work_h = torch.empty_like(hx)
    dummy = hx.new_empty((1,), dtype=torch.int64)
    block_h = triton.next_power_of_2(hidden)

    def run():
        persistent_fp_gru_kernel[(batch,)](
            gates,
            hx,
            weight,
            bias,
            out,
            final_h,
            work_h,
            dummy,
            dummy,
            steps,
            batch,
            hidden,
            0,
            hidden,
            PACKED=False,
            REVERSE=False,
            BLOCK_H=block_h,
            BLOCK_K=32,
            num_warps=4,
            **options,
        )
        return out, final_h, work_h

    return run


class Operator(BenchmarkOperator):
    DEFAULT_PRECISION = "fp16"
    DEFAULT_METRICS = ["latency", "speedup", "accuracy"]
    FWD_ONLY = True

    def get_available_num_inputs(self) -> int:
        return len(SHAPES)

    def get_input_iter(self) -> Generator:
        for shape in SHAPES:
            yield _inputs(*shape, self.dtype, self.device)

    def enable_fp16(self):
        """Inputs already have the selected activation dtype. Keep FP32 bias."""

    def enable_bf16(self):
        """Keep the provider's FP16 weights and FP32 bias for BF16 activations."""

    @register_x_val(label="(Batch, Steps, Hidden)")
    def get_x_val(self, example_inputs):
        gates, hx, _, _ = example_inputs
        return (hx.shape[0], gates.shape[0], hx.shape[1])

    @register_benchmark(
        baseline=True, enabled=is_cuda(), fwd_only=True, tags=["triton"]
    )
    def baseline(self, gates, hx, weight, bias) -> Callable:
        return _provider(gates, hx, weight, bias, forwarding=False)

    @register_benchmark(enabled=HAS_FORWARDING, fwd_only=True, tags=["triton"])
    def forwarding(self, gates, hx, weight, bias) -> Callable:
        return _provider(gates, hx, weight, bias, forwarding=True)

    def accuracy(self, fn, baseline_fn) -> bool:
        # Poison both providers' reusable buffers to detect stale output.
        for run in (fn, baseline_fn):
            for tensor in run():
                tensor.fill_(float("nan"))
        actual = fn()
        expected = baseline_fn()
        return len(actual) == len(expected) == 3 and all(
            torch.isfinite(got).all().item()
            and torch.equal(got.view(torch.uint8), ref.view(torch.uint8))
            for got, ref in zip(actual, expected)
        )
