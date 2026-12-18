import unittest

import torch

import tilelang_matmul
from matmul_precision import round_to_tf32


def tf32_reference(a, b):
    return (round_to_tf32(a).double() @ round_to_tf32(b).double()).float()


@unittest.skipUnless(torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8,
                     "SM80 or later is required")
class TileLangMatmulTest(unittest.TestCase):
    def test_tuned_kernel_is_reused_and_writes_the_full_output(self):
        generator = torch.Generator(device="cuda").manual_seed(42)
        first_kernel = None
        for _ in range(2):
            a = torch.randn((65, 33), generator=generator, device="cuda")
            b = torch.randn((33, 97), generator=generator, device="cuda")
            out = a.new_full((65, 97), float("nan"))
            self.assertIs(tilelang_matmul.matmul(a, b, out), out)
            torch.testing.assert_close(out, tf32_reference(a, b), rtol=1e-4, atol=2.5e-4)
            kernel = tilelang_matmul.specialize(a, b)
            if first_kernel is None:
                first_kernel = kernel
            else:
                self.assertIs(kernel, first_kernel)

    def test_all_candidate_tiles_handle_partial_tiles(self):
        generator = torch.Generator(device="cuda").manual_seed(17)
        a = torch.randn((65, 33), generator=generator, device="cuda")
        b = torch.randn((33, 97), generator=generator, device="cuda")
        expected = tf32_reference(a, b)
        compiler = tilelang_matmul._compiler(a.device, autotune=False)
        for config in tilelang_matmul._CONFIGS:
            with self.subTest(config=config):
                out = a.new_full(expected.shape, float("nan"))
                compiler(65, 97, 33, "tf32", **config)(a, b, out)
                torch.testing.assert_close(out, expected, rtol=1e-4, atol=2.5e-4)
        out = a.new_full(expected.shape, float("nan"))
        self.assertIs(tilelang_matmul.matmul(a, b, out, autotune=False), out)
        torch.testing.assert_close(out, expected, rtol=1e-4, atol=2.5e-4)

    def test_tf32_rounding_at_halfway_values(self):
        a = torch.tensor([[1 + 2**-11, -1 - 2**-11]], device="cuda")
        b = torch.eye(2, device="cuda")
        out = torch.empty_like(a)
        tilelang_matmul.matmul(a, b, out, autotune=False)
        expected = torch.tensor([[1 + 2**-10, -1 - 2**-10]], device="cuda")
        torch.testing.assert_close(out, expected, rtol=0, atol=0)

    def test_empty_dimensions(self):
        for m, n, k in ((0, 7, 5), (7, 0, 5), (7, 5, 0)):
            with self.subTest(shape=(m, n, k)):
                a = torch.empty((m, k), device="cuda")
                b = torch.empty((k, n), device="cuda")
                out = a.new_full((m, n), float("nan"))
                self.assertIs(tilelang_matmul.matmul(a, b, out), out)
                torch.testing.assert_close(out, torch.zeros_like(out))

    def test_invalid_matrices_are_rejected_before_launch(self):
        a = torch.empty((16, 16), device="cuda")
        b, out = torch.empty_like(a), torch.empty_like(a)
        misaligned = a.new_empty(a.numel() + 1)[1:].view_as(a)
        for args, message in (
            ((a.flatten(), b, out), r"Expected a\[M, K\]"),
            ((a, b[:8], out), r"Expected a\[M, K\]"),
            ((a, b, out[:8]), "Expected out shape"),
            ((a, b.cpu(), out), "same CUDA device"),
            ((a, b, out.double()), "float32"),
            ((a.T, b, out), "contiguous"),
            ((a, b, misaligned), "32-byte aligned"),
            ((a, b, a), "must not share storage"),
        ):
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                tilelang_matmul.matmul(*args)


if __name__ == "__main__":
    unittest.main()
