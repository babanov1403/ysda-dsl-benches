import cutlass
import cutlass.cute as cute
from quack.autotuner import AutotuneConfig

from common.run import autotunable

"""
Change log:
- add vectorized element load
- scan thread totals with warp shuffles
"""

GROUP_SIZE: cutlass.Constexpr = 256
WARP_SIZE: cutlass.Constexpr = cute.arch.WARP_SIZE
NUM_WARPS: cutlass.Constexpr = GROUP_SIZE // WARP_SIZE
V: cutlass.Constexpr = 24 # like in cub


@cute.jit
def warp_inclusive_scan(value: cutlass.Float32, lane: cutlass.Int32, width: cutlass.Constexpr):
    for d in cutlass.range_constexpr((width - 1).bit_length()):
        offset = 1 << d
        prev = cute.arch.shuffle_sync_up(value, offset)
        if lane >= offset:
            value += prev
    return value


@cute.jit
def block_exclusive_scan(value: cutlass.Float32, tid: cutlass.Int32):
    lane = tid % WARP_SIZE
    warp = tid // WARP_SIZE
    warp_sums = cutlass.Array(cutlass.Float32, (NUM_WARPS,), space=cutlass.AddressSpace.smem)

    prefix = warp_inclusive_scan(value, lane, WARP_SIZE)
    if lane == WARP_SIZE - 1:
        warp_sums[warp] = prefix
    cute.arch.sync_threads()

    # All lanes of warp 0 participate in the shuffles, including the zero-padded lanes.
    if warp == 0:
        total = cutlass.Float32(0)
        if lane < NUM_WARPS:
            total = warp_sums[lane]
        total = warp_inclusive_scan(total, lane, NUM_WARPS)
        if lane < NUM_WARPS:
            warp_sums[lane] = total
    cute.arch.sync_threads()

    # Start each thread's local scan at the sum of all preceding threads.
    prev_sum = cute.arch.shuffle_sync_up(prefix, 1)
    if lane == 0:
        prev_sum = cutlass.Float32(0)
    if warp > 0:
        prev_sum += warp_sums[warp - 1]
    return prev_sum


@cute.kernel
def prefix_sum_kernel(inp: cute.Tensor, out: cute.Tensor):
    tid, _, _ = cute.arch.thread_idx()
    bid, _, _ = cute.arch.block_idx()
    tidx = bid * GROUP_SIZE + tid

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

    thread_sum = rx.load().reduce(
        cute.ReductionOp.ADD,
        cutlass.Float32(0),
        reduction_profile=0,
    )
    prev_sum = block_exclusive_scan(thread_sum, tid)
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

    for i in cutlass.range_constexpr(V):
        j = tid + i * GROUP_SIZE

        if (j < GROUP_SIZE * V - 1) & (base + j < out.shape[0]):
            out[base + j] += out[base - 1]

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
