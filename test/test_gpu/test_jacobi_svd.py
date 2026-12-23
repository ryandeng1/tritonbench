import unittest
from unittest.mock import patch

import torch
from tritonbench.operators import load_opbench_by_name
from tritonbench.operators.jacobi_svd import operator as jacobi
from tritonbench.utils.env_utils import is_cuda_available
from tritonbench.utils.parser import get_parser


def _operator(device):
    args, extra = get_parser().parse_known_args(
        ["--op", "jacobi_svd", "--device", device]
    )
    return load_opbench_by_name("jacobi_svd")(args, extra)


class TestJacobiSVD(unittest.TestCase):
    def test_discovery_and_inputs(self):
        op = _operator("cpu")
        self.assertTrue(op.get_backend("baseline").baseline)
        self.assertEqual(op.get_backend("forwarding").enabled, jacobi._HAS_FORWARDING)
        inputs = list(op.get_input_iter())
        self.assertEqual(len(inputs), op.get_available_num_inputs())
        self.assertEqual(len(inputs), 6)
        for i, (m, n) in enumerate(((23, 3), (4, 64), (256, 4))):
            self.assertEqual(op.get_x_val(inputs[i]), ("values", 4096, m, n))
            self.assertEqual(op.get_x_val(inputs[i + 3]), ("full", 4096, m, n))
            self.assertTrue(torch.equal(inputs[i][0], inputs[i + 3][0]))

    def test_upstream_fallback(self):
        op = _operator("cpu")
        a, _ = next(op.get_input_iter())
        with (
            patch.object(torch.Tensor, "is_cuda", True),
            patch.object(jacobi, "_HAS_FORWARDING", False),
            patch.object(jacobi, "_small_jacobi_svd_kernel") as kernel,
        ):
            op.baseline(a, True)()
            opts = kernel.__getitem__.return_value.call_args.kwargs
            self.assertNotIn("enable_drf_forwarding", opts)
            self.assertNotIn("drf_forwarding_grid_x", opts)
            with self.assertRaisesRegex(RuntimeError, "DRF forwarding"):
                op.forwarding(a, True)

    def _launch(self, provider, a, vectors, forwarding):
        # Intercept the real launch to access workspace without changing the benchmark.
        name = "_small_jacobi_svd_kernel" if vectors else "_small_jacobi_svals_kernel"
        kernel = getattr(jacobi, name)
        grid = (a.shape[0],)
        with patch.object(jacobi, name) as proxy:
            launch = proxy.__getitem__.return_value
            launch.side_effect = kernel[grid]
            run = provider(a, vectors)
            run()
            proxy.__getitem__.assert_called_once_with(grid)
            args, opts = launch.call_args
            self.assertEqual(opts["num_warps"], 1 if max(a.shape[1:]) <= 64 else 4)
            self.assertEqual(opts.get("enable_drf_forwarding", False), forwarding)
            self.assertEqual(
                opts.get("drf_forwarding_grid_x", 0),
                grid[0] if forwarding and vectors else 0,
            )
            return run, args[1:3] if vectors else args[1:2]

    @unittest.skipUnless(is_cuda_available(), "requires CUDA")
    def test_against_reference(self):
        op = _operator("cuda")
        for a, vectors in op.get_input_iter():
            op.example_inputs = (a, vectors)
            with self.subTest(case=op.get_x_val(op.example_inputs)):
                before = a.clone()
                base, scratch = self._launch(op.baseline, a, vectors, False)
                # Also exercise the CPU FP64 reference on upstream Triton.
                provider = op.forwarding if jacobi._HAS_FORWARDING else op.baseline
                run, work = self._launch(provider, a, vectors, jacobi._HAS_FORWARDING)
                expected = [x.clone() for x in scratch]
                for x in work:
                    x.fill_(float("nan"))
                self.assertTrue(op.accuracy(run, base))
                for x, y in zip(work, expected):
                    self.assertTrue(torch.isfinite(x).all().item())
                    self.assertTrue(
                        torch.equal(x.view(torch.uint8), y.view(torch.uint8))
                    )
                self.assertTrue(torch.equal(a, before))
