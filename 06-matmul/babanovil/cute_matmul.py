"""Editable CuTeDSL matmul for contiguous FP32 CUDA matrices."""

from functools import lru_cache

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch


@cute.kernel
def matmul_kernel(a: cute.Tensor, b: cute.Tensor, c: cute.Tensor):
    # Starter: one thread computes C[row, col]. Replace this body to try another layout.
    thread, _, _ = cute.arch.thread_idx()
    block, _, _ = cute.arch.block_idx()
    threads, _, _ = cute.arch.block_dim()
    index = cutlass.Int64(block) * threads + thread
    row = index // c.shape[1]
    col = index % c.shape[1]
    if row < c.shape[0]:
        total = cutlass.Float32(0.0)
        for k in cutlass.range(a.shape[1]):
            total += a[row, k] * b[k, col]
        c[row, col] = total


@cute.jit
def launch(a: cute.Tensor, b: cute.Tensor, c: cute.Tensor, stream: cuda.CUstream):
    threads = 256
    blocks = cute.ceil_div(c.shape[0] * c.shape[1], threads)
    matmul_kernel(a, b, c).launch(grid=(blocks, 1, 1), block=(threads, 1, 1), stream=stream)


@lru_cache(maxsize=32)
def _compile(m, n, k, device):
    def matrix(rows, cols):
        return cute.runtime.make_fake_tensor(
            cutlass.Float32, (rows, cols), stride=(cols, 1), assumed_align=4,
        )

    with torch.cuda.device(device):
        return cute.compile(
            launch, matrix(m, k), matrix(k, n), matrix(m, n),
            cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
            options="--enable-tvm-ffi",
        )


def matmul(a, b):
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[0]:
        raise ValueError("Expected A[M, K] and B[K, N]")
    if not a.is_cuda or b.device != a.device or a.dtype != torch.float32 or b.dtype != torch.float32:
        raise ValueError("Expected FP32 tensors on the same CUDA device")
    if not a.is_contiguous() or not b.is_contiguous():
        raise ValueError("Expected contiguous row-major matrices")
    m, k = a.shape
    n = b.shape[1]
    if k == 0:
        return a.new_zeros((m, n))
    c = a.new_empty((m, n))
    if c.numel():
        _compile(m, n, k, a.device)(a, b, c)
    return c
