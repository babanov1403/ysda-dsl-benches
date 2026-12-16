"""Triton-ядра для транспонирования непрерывных матриц ``float32``.

Вход ``x`` имеет логическую форму ``(rows, cols)``, а ``out`` — свежая
непрерывная память формы ``(cols, rows)``. Ядра используют flat-addressing,
поэтому не принимают stride: контракт намеренно ограничен contiguous 2D входом.
"""

import triton
import triton.language as tl
from triton.experimental import gluon
from triton.experimental.gluon import language as gl


# Gluon layouts являются compile-time объектами. Контракт фиксирует TILE=32,
# поэтому это распределение покрывает ровно один tile 32x32 четырьмя warp.
_SHARED_LOAD_LAYOUT = gl.BlockedLayout(
    size_per_thread=[1, 1], threads_per_warp=[1, 32], warps_per_cta=[4, 1], order=[1, 0]
)
# После permute descriptor имеет логическую форму (col, row). Для
# коалесцированной global store lanes снова идут по последней оси row.
_SHARED_STORE_LAYOUT = gl.BlockedLayout(
    size_per_thread=[1, 1], threads_per_warp=[1, 32], warps_per_cta=[4, 1], order=[1, 0]
)
# При tile32x32 это physical_col = col ^ row — та же схема, что CUDA/CuTe.
_SHARED_SWIZZLED_LAYOUT = gl.SwizzledSharedLayout(vec=1, per_phase=1, max_phase=32, order=[1, 0])
# max_phase=1: XOR-маска всегда нулевая. Получается обычный row-major
# shared tile 32x32: без padding и без перестановки физических адресов.
_SHARED_PLAIN_LAYOUT = gl.SwizzledSharedLayout(vec=1, per_phase=1, max_phase=1, order=[1, 0])
# Identity mapping in row-major order, plus one element after each logical row:
# offset = row * 33 + col.  PaddedSharedLayout makes this address transform
# explicit in Gluon IR, unlike an implicit physical shape change.
_SHARED_PADDING_LAYOUT = gl.PaddedSharedLayout.with_identity_for(
    [[32, 1]], [32, 32], [1, 0]
)


@triton.jit
def transpose_naive_kernel(
    x_ptr,
    out_ptr,
    rows,
    cols,
    BLOCK_SIZE: tl.constexpr = 256,
):
    """Плоский обход входа с разрозненной записью в транспонированный выход.

    Grid: ``(triton.cdiv(rows * cols, BLOCK_SIZE),)``.
    """
    block_start = tl.program_id(0) * BLOCK_SIZE
    linear = block_start + tl.arange(0, BLOCK_SIZE)
    numel = rows * cols
    mask = linear < numel

    # Вход непрерывен по строкам; адрес выхода (col, row) также вычисляется
    # напрямую в его непрерывном (cols, rows) представлении.
    row = linear // cols
    col = linear - row * cols
    values = tl.load(x_ptr + linear, mask=mask)
    tl.store(out_ptr + col * rows + row, values, mask=mask)


@triton.jit
def transpose_tiled_kernel(
    x_ptr,
    out_ptr,
    rows,
    cols,
    TILE: tl.constexpr = 32,
):
    """2D tiled transpose with an explicit logical layout conversion.

    Grid: ``(triton.cdiv(rows, TILE), triton.cdiv(cols, TILE))``.  ``tl.trans``
    changes the tensor's logical layout.  Ordinary Triton intentionally leaves
    materialisation in registers/shared memory and any shared-memory swizzle to
    the compiler/backend; this kernel does not claim a manually guaranteed
    shared-memory swizzle.
    """
    row = tl.program_id(0) * TILE + tl.arange(0, TILE)
    col = tl.program_id(1) * TILE + tl.arange(0, TILE)
    mask = (row[:, None] < rows) & (col[None, :] < cols)

    tile = tl.load(x_ptr + row[:, None] * cols + col[None, :], mask=mask, other=0.0)
    transposed = tl.trans(tile)
    tl.store(
        out_ptr + col[:, None] * rows + row[None, :],
        transposed,
        mask=(col[:, None] < cols) & (row[None, :] < rows),
    )


@gluon.jit
def transpose_shared_kernel(
    x_ptr,
    out_ptr,
    rows,
    cols,
    TILE: gl.constexpr = 32,
    SHARED_KIND: gl.constexpr = 2,
):
    """Transpose через явно выделенную plain или swizzled shared memory.

    Входной layout даёт каждому warp непрерывные столбцы при чтении. После
    перестановки shared descriptor имеет оси ``(col, row)``; такой же blocked
    layout даёт warp непрерывные элементы по ``row`` при глобальной записи.
    SHARED_KIND=0 задаёт обычный row-major tile без padding; 1 задаёт
    PaddedSharedLayout (physical stride 33); 2 включает XOR-swizzle. После CTA
    barrier descriptor читается с переставленными осями;
    в отличие от ``transpose_tiled_kernel`` shared-memory стратегия задана явно.

    Grid: ``(triton.cdiv(rows, TILE), triton.cdiv(cols, TILE))``; launch with
    ``num_warps=4``.
    """
    gl.static_assert(TILE == 32, "transpose_shared_kernel использует tile 32x32")
    row = gl.program_id(0) * TILE + gl.arange(0, TILE, gl.SliceLayout(1, _SHARED_LOAD_LAYOUT))
    col = gl.program_id(1) * TILE + gl.arange(0, TILE, gl.SliceLayout(0, _SHARED_LOAD_LAYOUT))
    load_mask = (gl.expand_dims(row, 1) < rows) & (gl.expand_dims(col, 0) < cols)
    x_offsets = gl.expand_dims(row, 1) * cols + gl.expand_dims(col, 0)
    values = gl.load(x_ptr + x_offsets, mask=load_mask, other=0.0)

    layout: gl.constexpr = (
        _SHARED_PADDING_LAYOUT if SHARED_KIND == 1 else
        (_SHARED_SWIZZLED_LAYOUT if SHARED_KIND == 2 else _SHARED_PLAIN_LAYOUT)
    )
    shared = gl.allocate_shared_memory(gl.float32, [TILE, TILE], layout)
    shared.store(values)
    gl.barrier()

    # Descriptor view, а не register ``trans``, переставляет логические оси.
    transposed = shared.permute([1, 0]).load(_SHARED_STORE_LAYOUT)
    out_col = gl.program_id(1) * TILE + gl.arange(0, TILE, gl.SliceLayout(1, _SHARED_STORE_LAYOUT))
    out_row = gl.program_id(0) * TILE + gl.arange(0, TILE, gl.SliceLayout(0, _SHARED_STORE_LAYOUT))
    store_mask = (gl.expand_dims(out_col, 1) < cols) & (gl.expand_dims(out_row, 0) < rows)
    out_offsets = gl.expand_dims(out_col, 1) * rows + gl.expand_dims(out_row, 0)
    gl.store(out_ptr + out_offsets, transposed, mask=store_mask)
