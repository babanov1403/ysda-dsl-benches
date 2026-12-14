"""Triton-ядра row-wise softmax для непрерывных 2D ``float32`` матриц."""

import triton
import triton.language as tl


@triton.jit
def softmax_wide_kernel(
    x_ptr,
    out_ptr,
    rows,
    cols,
    BLOCK_SIZE: tl.constexpr = 256,
):
    """Softmax строки, целиком помещающейся в один degree-of-parallelism блок.

    Launcher обязан передать ``BLOCK_SIZE=triton.next_power_of_2(cols)`` и
    использовать grid ``(rows,)``.  Неиспользуемый хвост получает ``-inf`` и
    потому не влияет на максимум и нормировку.
    """
    row = tl.program_id(0)
    offsets = tl.arange(0, BLOCK_SIZE)
    mask = offsets < cols
    row_ptr = x_ptr + row * cols

    values = tl.load(row_ptr + offsets, mask=mask, other=-float("inf"))
    row_max = tl.max(values, axis=0)
    numerators = tl.exp(values - row_max)
    denominator = tl.sum(numerators, axis=0)
    tl.store(out_ptr + row * cols + offsets, numerators / denominator, mask=mask)


@triton.jit
def softmax_online_kernel(
    x_ptr,
    out_ptr,
    rows,
    cols,
    BLOCK_SIZE: tl.constexpr = 256,
):
    """Two-pass online softmax for arbitrarily wide rows, one CTA per row.

    First pass keeps running maximum and normaliser for chunks of ``BLOCK_SIZE``.
    Second pass writes probabilities using the final pair.  Grid: ``(rows,)``.
    """
    row = tl.program_id(0)
    row_ptr = x_ptr + row * cols
    offsets = tl.arange(0, BLOCK_SIZE)

    running_max = -float("inf")
    running_sum = 0.0
    for start in range(0, cols, BLOCK_SIZE):
        column = start + offsets
        values = tl.load(row_ptr + column, mask=column < cols, other=-float("inf"))
        chunk_max = tl.max(values, axis=0)
        next_max = tl.maximum(running_max, chunk_max)
        # В первом chunk старый max равен -inf; явно обнуляем его вклад, чтобы
        # не полагаться на неопределённое выражение exp(-inf - -inf).
        old_scale = tl.where(start == 0, 0.0, tl.exp(running_max - next_max))
        running_sum = running_sum * old_scale + tl.sum(tl.exp(values - next_max), axis=0)
        running_max = next_max

    for start in range(0, cols, BLOCK_SIZE):
        column = start + offsets
        mask = column < cols
        values = tl.load(row_ptr + column, mask=mask, other=-float("inf"))
        tl.store(out_ptr + row * cols + column, tl.exp(values - running_max) / running_sum, mask=mask)
