"""Ядра CuTe DSL для транспонирования непрерывной FP32-матрицы.

``common._cute_runner`` allocates ``out`` with the input shape.  The caller
переформатирует это хранилище в (N, M), поэтому ниже запись намеренно идёт
по плоскому row-major адресу ``col * M + row``.
"""

import cutlass
import cutlass.cute as cute
from quack.autotuner import AutotuneConfig

from common.run import autotunable


@cute.kernel
def _transpose_naive_kernel(
    x: cute.Tensor,
    out: cute.Tensor,
    threads_per_block: cutlass.Constexpr,
):
    tid, _, _ = cute.arch.thread_idx()
    block, _, _ = cute.arch.block_idx()
    linear = block * threads_per_block + tid
    rows = x.shape[0]
    cols = x.shape[1]

    if linear < rows * cols:
        row = linear // cols
        col = linear - row * cols
        # Нужен одномерный вид: сам out всё ещё имеет форму (M, N).
        cutlass.make_array_view(out)[col * rows + row] = x[row, col]


@cute.kernel
def _transpose_shared_kernel(
    x: cute.Tensor,
    out: cute.Tensor,
    tile_dim: cutlass.Constexpr,
    block_rows: cutlass.Constexpr,
    swizzled: cutlass.Constexpr,
):
    tx, ty, _ = cute.arch.thread_idx()
    bx, by, _ = cute.arch.block_idx()
    rows = x.shape[0]
    cols = x.shape[1]
    row0 = by * tile_dim
    col0 = bx * tile_dim

    # Физическая XOR-раскладка колонок убирает типичный bank conflict 32x32
    # при транспонировании. Логические координаты не меняются.
    tile = cutlass.Array(
        cutlass.Float32, (tile_dim * tile_dim,), space=cutlass.AddressSpace.smem
    )
    for local_row in cutlass.range(ty, tile_dim, block_rows):
        row = row0 + local_row
        col = col0 + tx
        if row < rows and col < cols:
            physical_col = tx
            if cutlass.const_expr(swizzled):
                physical_col = tx ^ (local_row & (tile_dim - 1))
            tile[local_row * tile_dim + physical_col] = x[row, col]

    cute.arch.sync_threads()

    # Читаем tile транспонированным и записываем плоский логический (N, M).
    for local_col in cutlass.range(ty, tile_dim, block_rows):
        row = row0 + tx
        col = col0 + local_col
        if row < rows and col < cols:
            physical_col = local_col
            if cutlass.const_expr(swizzled):
                physical_col = local_col ^ (tx & (tile_dim - 1))
            cutlass.make_array_view(out)[col * rows + row] = (
                tile[tx * tile_dim + physical_col]
            )


@autotunable(configs=[AutotuneConfig()])
@cute.jit
def transpose_naive(
    x: cute.Tensor,
    out: cute.Tensor,
    threads_per_block: cutlass.Constexpr = 256,
):
    """Одно coalesced-чтение на элемент; записи имеют шаг M."""
    _transpose_naive_kernel(x, out, threads_per_block).launch(
        grid=(cute.ceil_div(x.shape[0] * x.shape[1], threads_per_block), 1, 1),
        block=(threads_per_block, 1, 1),
    )


@autotunable(configs=[AutotuneConfig()])
@cute.jit
def transpose_shared(
    x: cute.Tensor,
    out: cute.Tensor,
    tile_dim: cutlass.Constexpr = 32,
    block_rows: cutlass.Constexpr = 8,
):
    """Блочный transpose через shared memory, включая хвосты нечётных форм."""
    _transpose_shared_kernel(x, out, tile_dim, block_rows, False).launch(
        grid=(cute.ceil_div(x.shape[1], tile_dim), cute.ceil_div(x.shape[0], tile_dim), 1),
        block=(tile_dim, block_rows, 1),
    )


@autotunable(configs=[AutotuneConfig()])
@cute.jit
def transpose_swizzled(
    x: cute.Tensor,
    out: cute.Tensor,
    tile_dim: cutlass.Constexpr = 32,
    block_rows: cutlass.Constexpr = 8,
):
    """Блочный transpose с XOR-раскладкой банков shared memory."""
    _transpose_shared_kernel(x, out, tile_dim, block_rows, True).launch(
        grid=(cute.ceil_div(x.shape[1], tile_dim), cute.ceil_div(x.shape[0], tile_dim), 1),
        block=(tile_dim, block_rows, 1),
    )
