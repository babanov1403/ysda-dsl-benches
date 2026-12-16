import triton
import triton.language as tl


@triton.jit
def prefix_sum_kernel(x_ptr, out_ptr, n, BLOCK_SIZE: tl.constexpr):
    tl.static_assert(False, "TODO: implement me!")
