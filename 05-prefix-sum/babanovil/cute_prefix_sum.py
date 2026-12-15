import cutlass
import cutlass.cute as cute
from quack.autotuner import AutotuneConfig

from common.run import autotunable

GROUP_SIZE: cutlass.Constexpr = 256
DEPTH: cutlass.Constexpr = GROUP_SIZE.bit_length() - 1


@cute.jit
def up(inp: cute.Tensor, shmem: cutlass.Array):
    tid, _, _ = cute.arch.thread_idx()
    bid, _, _ = cute.arch.block_idx()
    bdim, _, _ = cute.arch.block_dim()

    base = bid * bdim
    tidx = base + tid
    n = inp.shape[0]
    if tidx < n:
        shmem[tid] = inp[tidx]
    cute.arch.sync_threads()

    for d in cutlass.range_constexpr(0, DEPTH):
        shift = 1 << d
        k = tid * (2 * shift)
        ai = k + shift - 1
        bi = k + 2 * shift - 1
        if (bi < GROUP_SIZE) & (base + bi < n):
            shmem[bi] += shmem[ai]
        cute.arch.sync_threads()


@cute.jit
def down(shmem: cutlass.Array, tid: cutlass.Int32):
    target_sum_position = tid + 1
    total = cutlass.Float32(0)
    while target_sum_position > 0:
        total += shmem[target_sum_position - 1]
        target_sum_position = target_sum_position & (target_sum_position - 1)
    return total


@cute.kernel
def prefix_sum_kernel(inp: cute.Tensor, out: cute.Tensor):
    tid, _, _ = cute.arch.thread_idx()
    bid, _, _ = cute.arch.block_idx()
    tidx = bid * GROUP_SIZE + tid
    shmem = cutlass.Array(cutlass.Float32, (GROUP_SIZE,), space=cutlass.AddressSpace.smem)

    up(inp, shmem)
    if tidx < inp.shape[0]:
        out[tidx] = down(shmem, tid)


@cute.kernel
def union_block_results_kernel(out: cute.Tensor):
    tid, _, _ = cute.arch.thread_idx()
    bid, _, _ = cute.arch.block_idx()
    base = (bid + 1) * GROUP_SIZE

    if (tid < GROUP_SIZE - 1) & (base + tid < out.shape[0]):
        out[base + tid] += out[base - 1]


@cute.jit
def scan_blocks(inp: cute.Tensor, out: cute.Tensor):
    n = inp.shape[0]
    blocks = cute.ceil_div(n, GROUP_SIZE)
    if cutlass.const_expr(n > 0):
        prefix_sum_kernel(inp, out).launch(grid=(blocks, 1, 1), block=(GROUP_SIZE, 1, 1))

    if cutlass.const_expr(n > GROUP_SIZE):
        full_blocks = n // GROUP_SIZE
        if cutlass.const_expr(full_blocks > 1):
            stride = out.stride[0]
            totals = cute.make_tensor(
                out.iterator + (GROUP_SIZE - 1) * stride,
                cute.make_layout((full_blocks,), stride=(GROUP_SIZE * stride,)),
            )
            scan_blocks(totals, totals)

        union_block_results_kernel(out).launch(grid=(blocks - 1, 1, 1), block=(GROUP_SIZE, 1, 1))

@autotunable(configs=[AutotuneConfig()])
@cute.jit
def prefix_sum(inp: cute.Tensor, out: cute.Tensor):
    scan_blocks(inp, out)