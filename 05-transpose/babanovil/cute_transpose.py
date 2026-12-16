import cutlass
import cutlass.cute as cute
from quack.autotuner import AutotuneConfig

from common.run import autotunable

GROUP_SIZE_X_TR: cutlass.Constexpr = 32
GROUP_SIZE_Y_TR: cutlass.Constexpr = 8
TILE_SIZE: cutlass.Constexpr = 32
WARP_ROWS: cutlass.Constexpr = GROUP_SIZE_X_TR // GROUP_SIZE_Y_TR


@cute.kernel
def transpose_kernel(inp: cute.Tensor, out: cute.Tensor, padding: cutlass.Constexpr, swizzle: cutlass.Constexpr):
    local_x, local_y, _ = cute.arch.thread_idx()
    bid_x, bid_y, _ = cute.arch.block_idx()
    h, w = inp.shape

    layout = cute.make_layout((TILE_SIZE, TILE_SIZE), stride=(TILE_SIZE + padding, 1))
    if cutlass.const_expr(swizzle):
        layout = cute.make_composed_layout(cute.make_swizzle(5, 0, 5), 0, layout)

    shmem = cutlass.Array(cutlass.Float32, (TILE_SIZE * (TILE_SIZE + padding),), space=cutlass.AddressSpace.smem)

    x = local_x + bid_x * TILE_SIZE
    for shift in cutlass.range_constexpr(WARP_ROWS):
        tile_y = WARP_ROWS * local_y + shift
        y = bid_y * TILE_SIZE + tile_y
        if x < w and y < h:
            shmem[layout((local_x, tile_y))] = inp[y, x]

    cute.arch.sync_threads()

    out_x = local_x + bid_y * TILE_SIZE
    for shift in cutlass.range_constexpr(WARP_ROWS):
        tile_y = WARP_ROWS * local_y + shift
        out_y = bid_x * TILE_SIZE + tile_y
        if out_x < h and out_y < w:
            out[out_y, out_x] = shmem[layout((tile_y, local_x))]


@autotunable(configs=[AutotuneConfig()])
@cute.jit
def transpose(inp: cute.Tensor, out: cute.Tensor, padding: cutlass.Constexpr, swizzle: cutlass.Constexpr):
    h, w = inp.shape
    out = cute.make_tensor(out.iterator, cute.make_layout((w, h), stride=(h, 1)))
    transpose_kernel(inp, out, padding, swizzle).launch(
        grid=(cute.ceil_div(w, TILE_SIZE), cute.ceil_div(h, TILE_SIZE), 1),
        block=(GROUP_SIZE_X_TR, GROUP_SIZE_Y_TR, 1),
    )
