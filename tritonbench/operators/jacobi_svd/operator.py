"""Compare ordinary and race-free TTIR forwarding on FlagGems Jacobi SVD."""

from typing import Callable, Generator

import torch
import triton
from tritonbench.utils.env_utils import is_cuda
from tritonbench.utils.triton_op import (
    BenchmarkOperator,
    register_benchmark,
    register_x_val,
)

from .kernels import _small_jacobi_svals_kernel, _small_jacobi_svd_kernel


def _supports_forwarding() -> bool:
    try:
        from triton.backends.nvidia.compiler import CUDAOptions
    except ImportError:
        return False
    return (
        is_cuda()
        and hasattr(CUDAOptions, "enable_drf_forwarding")
        and hasattr(CUDAOptions, "drf_forwarding_grid_x")
    )


_HAS_FORWARDING = _supports_forwarding()
_SHAPES = ((23, 3), (4, 64), (256, 4))


def _make_run(a: torch.Tensor, vectors: bool, forwarding: bool) -> Callable:
    if not a.is_cuda or a.dtype != torch.float32 or not a.is_contiguous():
        raise ValueError("jacobi_svd requires contiguous FP32 CUDA matrices")
    batch, m, n = a.shape
    if (m, n) not in _SHAPES or batch < 1 or a.numel() >= 2**31:
        raise ValueError(f"Unsupported Jacobi batch shape {tuple(a.shape)}")
    k, rows = min(m, n), max(m, n)
    # Match FlagGems. In particular, 4x64 uses a single warp.
    launch = dict(
        M=m,
        N=n,
        K=k,
        ROWS=rows,
        TALL=m >= n,
        BLOCK_R=triton.next_power_of_2(rows),
        BLOCK_K=triton.next_power_of_2(k),
        SWEEPS=8,
        num_warps=1 if rows <= 64 else 4,
    )
    grid = (batch,)
    if forwarding and not _HAS_FORWARDING:
        raise RuntimeError("This Triton build lacks CUDA DRF forwarding")
    if _HAS_FORWARDING:
        launch["enable_drf_forwarding"] = forwarding
    if forwarding and vectors:
        # Specialize the proof of disjoint scratch rows to this exact launch.
        launch["drf_forwarding_grid_x"] = grid[0]

    # Each invocation initializes the scratch rows before the first sweep.
    a_work = a.new_empty((batch, k, rows))
    s = a.new_empty((batch, k))
    if vectors:
        kernel = _small_jacobi_svd_kernel
        v_work = a.new_empty((batch, k, k))
        u = a.new_empty((batch, m, k))
        v = a.new_empty((batch, n, k))
        args = (a, a_work, v_work, u, s, v)
        result = (u, s, v)
    else:
        kernel = _small_jacobi_svals_kernel
        args = (a, a_work, s)
        result = s

    def run():
        kernel[grid](*args, **launch)
        return result

    return run


class Operator(BenchmarkOperator):
    FWD_ONLY = True
    DEFAULT_PRECISION = "fp32"
    DEFAULT_METRICS = ["latency", "speedup", "accuracy"]

    def get_available_num_inputs(self) -> int:
        return 2 * len(_SHAPES)

    def get_input_iter(self) -> Generator:
        for vectors in (False, True):
            for m, n in _SHAPES:
                # A local CPU generator keeps inputs identical across providers,
                # modes, and single-input runs.
                a = torch.randn(
                    (4096, m, n),
                    dtype=torch.float32,
                    device="cpu",
                    generator=torch.Generator().manual_seed(541),
                )
                yield a.to(self.device), vectors

    @register_x_val(label="mode, batch, M, N")
    def get_x_val(self, example_inputs):
        a, vectors = example_inputs
        return ("full" if vectors else "values", *a.shape)

    @register_benchmark(
        baseline=True, enabled=is_cuda(), fwd_only=True, tags=["triton"]
    )
    def baseline(self, a, vectors) -> Callable:
        return _make_run(a, vectors, forwarding=False)

    @register_benchmark(enabled=_HAS_FORWARDING, fwd_only=True, tags=["triton"])
    def forwarding(self, a, vectors) -> Callable:
        return _make_run(a, vectors, forwarding=True)

    def accuracy(self, fn: Callable, baseline_fn: Callable) -> bool:
        a, vectors = self.example_inputs

        def rerun(call):
            output = call()
            for x in output if vectors else (output,):
                x.fill_(float("nan"))
            output = call()
            return output if vectors else (output,)

        actual, reference = rerun(fn), rerun(baseline_fn)
        if any(
            not torch.equal(x.view(torch.uint8), y.view(torch.uint8))
            for x, y in zip(actual, reference, strict=True)
        ):
            return False

        # Independently validate the decomposition outside timing. The full
        # kernel returns reduced U, S, V, with columns of V in the last axis.
        matrix = a.cpu().double()
        s = actual[1 if vectors else 0].cpu().double()
        try:
            torch.testing.assert_close(
                s, torch.linalg.svdvals(matrix), rtol=3e-5, atol=3e-6
            )
            if vectors:
                u, v = actual[0].cpu().double(), actual[2].cpu().double()
                residual = (u * s[:, None, :]) @ v.mT - matrix
                relative = torch.linalg.matrix_norm(
                    residual
                ) / torch.linalg.matrix_norm(matrix).clamp_min(1)
                if not bool((relative < 3e-5).all()):
                    return False
                eye = torch.eye(s.shape[-1], dtype=s.dtype)
                for q in (u, v):
                    if not bool(((q.mT @ q - eye).abs() < 3e-5).all()):
                        return False
        except AssertionError:
            return False
        return True
