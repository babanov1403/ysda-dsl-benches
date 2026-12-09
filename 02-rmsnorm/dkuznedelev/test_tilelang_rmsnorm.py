import unittest

import torch

from tilelang_rmsnorm import EPS, rmsnorm, rmsnorm_


@unittest.skipUnless(torch.cuda.is_available(), "CUDA is required")
class TileLangRMSNormTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)

    def assert_rmsnorm(self, y, x, w):
        xf = x.float()
        expected = (xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + EPS) * w.float()).to(x.dtype)
        tolerance = torch.finfo(x.dtype).eps
        torch.testing.assert_close(y, expected, rtol=tolerance, atol=1e-6)

    def test_packed_rows_with_partial_cta(self):
        for width, rows in ((256, 1), (256, 9), (512, 3), (512, 5)):
            with self.subTest(width=width, rows=rows):
                x = torch.randn(rows, width, device="cuda", dtype=torch.bfloat16)
                w = torch.randn(width, device="cuda", dtype=torch.float32)
                self.assert_rmsnorm(rmsnorm(x, w), x, w)

    def test_streaming_and_mixed_precision(self):
        for dtype, width in (
            (torch.float32, 257),
            (torch.float16, 257),
            (torch.bfloat16, 1024),
            (torch.bfloat16, 4096),
            (torch.bfloat16, 16384),
        ):
            with self.subTest(dtype=dtype, width=width):
                x = torch.randn(3, width, device="cuda", dtype=dtype)
                w = torch.randn(width, device="cuda", dtype=dtype if width == 1024 else torch.float32)
                self.assert_rmsnorm(rmsnorm(x, w), x, w)

    def test_wide_rows_with_unequal_shard_norms(self):
        for width in (32768, 65536, 131072, 262144):
            with self.subTest(width=width):
                values = torch.linspace(-3, 1, width, device="cuda")
                x = torch.stack((values, values.flip(0), values + 4)).bfloat16()
                w = torch.randn(width, device="cuda", dtype=torch.float32)
                for _ in range(3):
                    self.assert_rmsnorm(rmsnorm(x, w), x, w)

    def test_misaligned_contiguous_views(self):
        x = torch.randn(1 + 9 * 256, device="cuda", dtype=torch.bfloat16)[1:].view(9, 256)
        w = torch.randn(257, device="cuda", dtype=torch.float32)[1:]
        self.assert_rmsnorm(rmsnorm(x, w), x, w)

    def test_explicit_block_size(self):
        x = torch.randn(3, 257, device="cuda", dtype=torch.bfloat16)
        w = torch.randn(257, device="cuda", dtype=torch.float32)
        out = torch.empty_like(x)
        rmsnorm_(*x.shape, BLOCK_SIZE=512, dtype="bfloat16", weight_dtype="float32")(x, w, out)
        self.assert_rmsnorm(out, x, w)

    def test_empty_and_zero(self):
        w = torch.ones(256, device="cuda")
        x = torch.empty(0, 256, device="cuda", dtype=torch.bfloat16)
        torch.testing.assert_close(rmsnorm(x, w), x)
        x = torch.zeros(3, 256, device="cuda", dtype=torch.bfloat16)
        torch.testing.assert_close(rmsnorm(x, w), x)

    def test_rejects_bad_inputs(self):
        x = torch.empty(2, 256, device="cuda", dtype=torch.bfloat16)
        with self.assertRaises(TypeError):
            rmsnorm(x, torch.empty(256, device="cuda", dtype=torch.float16))
        with self.assertRaises(ValueError):
            rmsnorm(x, torch.empty(255, device="cuda"))
        with self.assertRaises(ValueError):
            rmsnorm_(2, 256, BLOCK_SIZE=48)


if __name__ == "__main__":
    unittest.main()
