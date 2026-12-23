import unittest
from unittest.mock import patch

import torch
from tritonbench.operators import load_opbench_by_name
from tritonbench.operators.persistent_gru import operator as gru
from tritonbench.utils.env_utils import apply_precision, is_cuda_available
from tritonbench.utils.parser import get_parser


def _operator(device):
    args, extra = get_parser().parse_known_args(
        ["--op", "persistent_gru", "--device", device]
    )
    return load_opbench_by_name("persistent_gru")(args, extra)


def _reference(gates, hx, weight, bias):
    # Round after each step to match the dtype of the stored recurrent state.
    steps = []
    x = hx.double()
    w, b = weight.double(), bias.double()
    for gate in gates.double():
        ir, iz, inn = gate.chunk(3, -1)
        rr, rz, rn = (x @ w.T + b).chunk(3, -1)
        reset, update = (ir + rr).sigmoid(), (iz + rz).sigmoid()
        new = (inn + reset * rn).tanh()
        x = ((x - new) * update + new).to(hx.dtype).double()
        steps.append(x)
    return torch.stack(steps)


class TestPersistentGRU(unittest.TestCase):
    def test_discovery_and_inputs(self):
        op = _operator("cpu")
        self.assertTrue(op.get_backend("baseline").baseline)
        self.assertEqual(op.get_backend("forwarding").enabled, gru.HAS_FORWARDING)
        self.assertEqual(op.get_available_num_inputs(), len(gru.SHAPES))
        op.example_inputs = next(op.get_input_iter())
        apply_precision(op, op.tb_args.precision)
        self.assertEqual(op.get_x_val(op.example_inputs), gru.SHAPES[0])
        self.assertEqual(
            [x.dtype for x in op.example_inputs],
            [torch.float16, torch.float16, torch.float16, torch.float32],
        )
        for a, b in zip(op.example_inputs, next(op.get_input_iter())):
            self.assertTrue(torch.equal(a, b))

    def test_upstream_fallback(self):
        op = _operator("cpu")
        inputs = next(op.get_input_iter())
        with (
            patch.object(gru, "HAS_FORWARDING", False),
            patch.object(gru, "persistent_fp_gru_kernel") as kernel,
        ):
            op.baseline(*inputs)()
            launch = kernel.__getitem__.return_value
            launch.assert_called_once()
            self.assertNotIn("enable_drf_forwarding", launch.call_args.kwargs)
            with self.assertRaisesRegex(RuntimeError, "enable_drf_forwarding"):
                op.forwarding(*inputs)

    @unittest.skipUnless(is_cuda_available(), "requires CUDA")
    def test_against_reference(self):
        op = _operator("cuda")
        for shape, inputs in zip(gru.SHAPES, op.get_input_iter()):
            with self.subTest(shape=shape):
                self.assertEqual(op.get_x_val(inputs), shape)
                before = tuple(x.clone() for x in inputs)
                expected = _reference(*inputs)
                baseline = op.baseline(*inputs)
                out, last, work = baseline()
                torch.testing.assert_close(out.double(), expected, atol=1e-3, rtol=3e-3)
                for state in (last, work):
                    self.assertTrue(torch.equal(state, out[-1]))
                if gru.HAS_FORWARDING:
                    self.assertTrue(op.accuracy(op.forwarding(*inputs), baseline))
                for x, y in zip(before, inputs):
                    self.assertTrue(torch.equal(x, y))
