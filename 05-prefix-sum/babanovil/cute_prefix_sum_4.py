import cutlass
import cutlass.cute as cute
from quack.autotuner import AutotuneConfig

from common.run import autotunable

"""
Change log from original:
- add vectorized element load
- save `out[base - 1]`
- swizzle shared memory for per-thread sums
"""

GROUP_SIZE: cutlass.Constexpr = 256
DEPTH: cutlass.Constexpr = GROUP_SIZE.bit_length() - 1
V: cutlass.Constexpr = 24 # like in cub


@cute.jit
def swizzle(i: cutlass.Int32):
    # For 256 FP32 sums, XOR the 3 row bits into the low 3 bank bits.
    layout = cute.make_composed_layout(
        cute.make_swizzle(3, 0, 5),
        0,
        cute.make_layout((GROUP_SIZE,)),
    )
    return layout(i)


@cute.jit
def up(shmem: cutlass.Array):
    tid, _, _ = cute.arch.thread_idx()
    bid, _, _ = cute.arch.block_idx()
    bdim, _, _ = cute.arch.block_dim()

    base = bid * bdim

    for d in cutlass.range_constexpr(0, DEPTH):
        shift = 1 << d
        k = tid * (2 * shift)
        ai = k + shift - 1
        bi = k + 2 * shift - 1
        if bi < GROUP_SIZE:
            shmem[swizzle(bi)] += shmem[swizzle(ai)]
        cute.arch.sync_threads()


@cute.jit
def down(shmem: cutlass.Array):
    target_sum_position = cute.arch.thread_idx()[0]
    total = cutlass.Float32(0)
    while target_sum_position > 0:
        total += shmem[swizzle(target_sum_position - 1)]
        target_sum_position = target_sum_position & (target_sum_position - 1)
    return total

@cute.kernel
def prefix_sum_kernel(inp: cute.Tensor, out: cute.Tensor):
    tid, _, _ = cute.arch.thread_idx()
    bid, _, _ = cute.arch.block_idx()
    bdim, _ , _ = cute.arch.block_dim()
    tidx = bid * GROUP_SIZE + tid
    shmem = cutlass.Array(cutlass.Float32, (GROUP_SIZE,), space=cutlass.AddressSpace.smem)

    tidx = bid * bdim + tid

    rx = cute.make_rmem_tensor((V,), cutlass.Float32)
    
    if (tidx + 1) * V  <= inp.shape[0]: # stride = 1, stride = V
        gx = cute.local_tile(inp, (V,), (tidx,)) # [[1 2] [3 4] [5 6] [7 8] [9]]
        cute.autovec_copy(gx, rx)
    else:
        for i in cutlass.range_constexpr(V):
            idx = tidx * V + i
            if idx < inp.shape[0]:
                rx[i] = inp[idx]
            else:
                rx[i] = cutlass.Float32(0)

    shmem[swizzle(tid)] = rx.load().reduce(
        cute.ReductionOp.ADD,
        cutlass.Float32(0),
        reduction_profile=0,
    )
    cute.arch.sync_threads()

    up(shmem)

    prev_sum = down(shmem)
    for i in cutlass.range_constexpr(V):
        prev_sum += rx[i]
        rx[i] = prev_sum

    if (tidx + 1) * V <= inp.shape[0]:
        gy = cute.local_tile(out, (V,), (tidx,))
        cute.autovec_copy(rx, gy)
    else:
        for i in cutlass.range_constexpr(V):
            if tidx * V + i < inp.shape[0]:
                out[tidx * V + i] = rx[i]

@cute.kernel
def union_block_results_kernel(out: cute.Tensor):
    tid, _, _ = cute.arch.thread_idx()
    bid, _, _ = cute.arch.block_idx()
    base = (bid + 1) * GROUP_SIZE * V
    saved = out[base - 1]
    for i in cutlass.range_constexpr(V):
        j = tid + i * GROUP_SIZE

        if (j < GROUP_SIZE * V - 1) & (base + j < out.shape[0]):
            out[base + j] += saved

@cute.jit
def scan_blocks(inp: cute.Tensor, out: cute.Tensor):
    n = inp.shape[0]
    blocks = cute.ceil_div(n, GROUP_SIZE * V)
    if cutlass.const_expr(n > 0):
        prefix_sum_kernel(inp, out).launch(grid=(blocks, 1, 1), block=(GROUP_SIZE, 1, 1))

    if cutlass.const_expr(n > GROUP_SIZE * V):
        full_blocks = n // (GROUP_SIZE * V)
        if cutlass.const_expr(full_blocks > 1):
            stride = out.stride[0]
            totals = cute.make_tensor(
                out.iterator + (GROUP_SIZE * V - 1) * stride,
                cute.make_layout((full_blocks,), stride=(GROUP_SIZE * V * stride,)),
            )
            scan_blocks(totals, totals)

        union_block_results_kernel(out).launch(grid=(blocks - 1, 1, 1), block=(GROUP_SIZE, 1, 1))

@autotunable(configs=[AutotuneConfig()])
@cute.jit
def prefix_sum(inp: cute.Tensor, out: cute.Tensor):
    scan_blocks(inp, out)