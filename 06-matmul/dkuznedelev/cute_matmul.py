import cutlass
import cutlass.cute as cute
from cuda.bindings.driver import CUstream
from quack.autotuner import AutotuneConfig

from common.run import autotunable


@cute.kernel
def matmul_kernel(a: cute.Tensor, b: cute.Tensor, out: cute.Tensor):
    # TODO
    pass


@autotunable(configs=[AutotuneConfig()])
@cute.jit
def matmul(a: cute.Tensor, b: cute.Tensor, out: cute.Tensor, stream: CUstream):
    threads = 256
    blocks = cute.ceil_div(cute.size(out), threads)
    matmul_kernel(a, b, out).launch(grid=(blocks, 1, 1), block=(threads, 1, 1), stream=stream)
