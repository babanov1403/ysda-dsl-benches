import torch
import tilelang
import tilelang.language as T


@tilelang.jit
def tilelang_transpose_(M: int, N: int, BLOCK_SIZE: int = 32, dtype="float32"):

    @T.prim_func
    def transpose_kernel(x: T.Tensor((M, N), dtype), out: T.Tensor((N, M), dtype)):
        with T.Kernel(T.ceildiv(M, BLOCK_SIZE), T.ceildiv(N, BLOCK_SIZE)) as (bm, bn):
            x_s = T.alloc_shared((BLOCK_SIZE, BLOCK_SIZE), dtype=dtype)
            out_s = T.alloc_shared((BLOCK_SIZE, BLOCK_SIZE), dtype=dtype)
            T.copy(
                x[bm * BLOCK_SIZE: (bm + 1) * BLOCK_SIZE, bn * BLOCK_SIZE: (bn + 1) * BLOCK_SIZE],
                x_s
            )
            T.transpose(x_s, out_s)
            T.copy(
                out_s,
                out[bn * BLOCK_SIZE: (bn + 1) * BLOCK_SIZE, bm * BLOCK_SIZE: (bm + 1) * BLOCK_SIZE],
            )

    return transpose_kernel


def specialize(kernel, x: torch.Tensor, block_size: int = 32):
    if x.ndim != 2 or not x.is_contiguous():
        raise ValueError("TileLang transpose requires a contiguous 2D input")
    return kernel(*x.shape, block_size, dtype=str(x.dtype).removeprefix("torch."))


def tilelang_transpose(x: torch.Tensor, BLOCK_SIZE: int = 32):
    rows, cols = x.shape
    out = x.new_empty((cols, rows))
    if rows != 0 and cols != 0:
        specialize(tilelang_transpose_, x, BLOCK_SIZE)(x, out)
    return out
