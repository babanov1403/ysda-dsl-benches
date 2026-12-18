import unittest
from functools import partial
from pathlib import Path

import torch
from cutlass.torch import current_stream

import cute_matmul
import tilelang_matmul
from common.inputs import make_inputs
from common.run import make_runner
from matmul_precision import DTYPES, TOLERANCES, round_to_tf32, torch_matmul_mode


def prepare_out(a, b):
    return a.new_full((a.size(0), b.size(1)), float("nan"))


def tilelang_run(a, b, *, precision):
    return tilelang_matmul.matmul(a, b, prepare_out(a, b), precision=precision, autotune=False)


def runners(precision):
    return {
        "cuda": make_runner("cuda", Path(__file__).with_name("cuda_matmul.cu"),
                            entry="tf32" if precision == "tf32" else "shared"),
        "cute": make_runner("cute", partial(cute_matmul.specialize, precision),
                            prepare=lambda a, b: (prepare_out(a, b), (current_stream(),))),
        "tilelang": partial(tilelang_run, precision=precision),
    }


@unittest.skipUnless(torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8,
                     "SM80 or later is required")
class MatmulTest(unittest.TestCase):
    def test_partial_tiles_and_empty_reduction(self):
        for precision, dtype in DTYPES.items():
            backends = runners(precision)
            rtol, atol = TOLERANCES[precision]
            for m, n, k in ((1, 1, 1), (7, 13, 5), (65, 97, 33), (17, 9, 0)):
                a, b = make_inputs((m, k), (k, n), dtype=dtype)
                with torch_matmul_mode("fp32"):
                    expected = round_to_tf32(a) @ round_to_tf32(b) if precision == "tf32" else a @ b
                for name, run in backends.items():
                    with self.subTest(precision=precision, backend=name, shape=(m, n, k)):
                        torch.testing.assert_close(run(a, b), expected, rtol=rtol, atol=atol)

    def test_tf32_rounding_halfway_values(self):
        a = torch.tensor([[1 + 2**-11, -1 - 2**-11]], device="cuda")
        b = torch.eye(2, device="cuda")
        expected = torch.tensor([[1 + 2**-10, -1 - 2**-10]], device="cuda")
        for name, run in runners("tf32").items():
            with self.subTest(backend=name):
                torch.testing.assert_close(run(a, b), expected, rtol=0, atol=0)

    def test_tf32_against_native_torch_on_unrounded_inputs(self):
        a, b = make_inputs((512, 512), (512, 512))
        with torch_matmul_mode("tf32"):
            expected = a @ b
        for name, run in runners("tf32").items():
            with self.subTest(backend=name):
                # cuBLAS can round ties differently or choose a more precise kernel.
                relative_error = (run(a, b) - expected).norm() / expected.norm()
                self.assertLess(relative_error.item(), 5e-4)


if __name__ == "__main__":
    unittest.main()
