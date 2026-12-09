import cutlass
import cutlass.cute as cute
from cuda.bindings.driver import CUstream
from quack.autotuner import AutotuneConfig

from common.run import autotunable


@cute.kernel
def matmul_kernel(a: cute.Tensor, b: cute.Tensor, out: cute.Tensor):
    tid, _, _ = cute.arch.thread_idx()
    bid, _, _ = cute.arch.block_idx()
    bdim, _, _ = cute.arch.block_dim()
    idx = cutlass.Int64(bid) * bdim + tid
    m, n = out.shape
    if idx < m * n:
        row, col = idx // n, idx % n
        acc = cutlass.Float32(0)
        for k in cutlass.range(a.shape[1]):
            acc += a[row, k] * b[k, col]
        out[row, col] = acc


@autotunable(configs=[AutotuneConfig()])
@cute.jit
def matmul(a: cute.Tensor, b: cute.Tensor, out: cute.Tensor, stream: CUstream):
    threads = 256
    blocks = cute.ceil_div(cute.size(out), threads)
    matmul_kernel(a, b, out).launch(grid=(blocks, 1, 1), block=(threads, 1, 1), stream=stream)
