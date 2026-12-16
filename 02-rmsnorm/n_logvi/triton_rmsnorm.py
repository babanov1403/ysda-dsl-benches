import triton
import triton.language as tl

from common.run import autotunable


@autotunable(
    configs=[
        triton.Config({"BLOCK_SIZE": block_size}, num_warps=num_warps)
        for block_size in (512, 1024, 2048, 4096, 8192)
        for num_warps in (2, 4, 8, 16)
    ],
    key=["n"],
)
@triton.jit
def rmsnorm_kernel(x_ptr, w_ptr, out_ptr, n, eps, BLOCK_SIZE: tl.constexpr = 256):
    # One program per row: sum of squares over the row, then scale it in a second pass.

    pid = tl.program_id(0)

    x_ptr += pid * n
    out_ptr += pid * n

    sum_of_squares = tl.zeros([BLOCK_SIZE], dtype=tl.float32)
    for slice_start in tl.range(0, n, BLOCK_SIZE):
        offsets = slice_start + tl.arange(0, BLOCK_SIZE)
        mask = offsets < n
        x = tl.load(x_ptr + offsets, mask, other=0)
        sum_of_squares += x * x

    total_sum = tl.sum(sum_of_squares)
    inv_rms = tl.rsqrt(total_sum / n + eps)

    for slice_start in tl.range(0, n, BLOCK_SIZE):
        offsets = slice_start + tl.arange(0, BLOCK_SIZE)
        mask = offsets < n
        x = tl.load(x_ptr + offsets, mask)
        w = tl.load(w_ptr + offsets, mask)
        out = x * w * inv_rms
        tl.store(out_ptr + offsets, out, mask)
