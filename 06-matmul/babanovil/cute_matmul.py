import cutlass
import cutlass.cute as cute
from cuda.bindings.driver import CUstream
from quack.autotuner import AutotuneConfig

from common.run import autotunable


@cute.kernel
def matmul_kernel(
    a: cute.Tensor, b: cute.Tensor, out: cute.Tensor,
    BM: cutlass.Constexpr, BN: cutlass.Constexpr, BK: cutlass.Constexpr,
):
    raise NotImplementedError("TODO: out[M, N] = a[M, K] @ b[K, N]")


@autotunable(configs=[AutotuneConfig()])
@cute.jit
def matmul(a: cute.Tensor, b: cute.Tensor, out: cute.Tensor, stream: CUstream):
    BM, BN, BK = 128, 128, 32
    grid = (cute.ceil_div(out.shape[0], BM), cute.ceil_div(out.shape[1], BN), 1)
    matmul_kernel(a, b, out, BM, BN, BK).launch(grid=grid, block=(256, 1, 1), stream=stream)
