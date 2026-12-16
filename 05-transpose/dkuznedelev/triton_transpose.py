import triton
import triton.language as tl


@triton.jit
def transpose_kernel(x, out, rows, cols, row_stride, col_stride, TILE: tl.constexpr):
    row = tl.program_id(0) * TILE + tl.arange(0, TILE)
    col = tl.program_id(1) * TILE + tl.arange(0, TILE)

    values = tl.load(
        x + row[:, None] * row_stride + col[None, :] * col_stride,
        mask=(row[:, None] < rows) & (col[None, :] < cols),
        other=0,
    )
    tl.store(
        out + col[:, None] * rows + row[None, :],
        tl.trans(values),
        mask=(col[:, None] < cols) & (row[None, :] < rows),
    )
