"""GEMM: scalar SIMT, tl.dot, TMA descriptors и контролируемые параметры pipeline.

Выход FP32. tl.dot для FP16 использует Tensor Cores; FP32 ieee — отдельный baseline.
Порядок CTA GROUP_M меняет L2 reuse, а не физическую раскладку shared memory.
"""

import torch
import triton
import triton.language as tl
from triton.tools.tensor_descriptor import TensorDescriptor


@triton.jit
def naive_gemm(A, B, C, M, N, K, BLOCK: tl.constexpr):
    p = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    row, col = p // N, p % N
    acc = tl.full((BLOCK,), 0, tl.float32)
    for k in range(K):
        a = tl.load(A + row * K + k, row < M, other=0).to(tl.float32)
        b = tl.load(B + k * N + col, row < M, other=0).to(tl.float32)
        acc += a * b
    tl.store(C + p, acc, p < M * N)


@triton.jit
def dot_gemm(
    A,
    B,
    C,
    M,
    N,
    K,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    GROUP_M: tl.constexpr,
    PIPE: tl.constexpr,
    WS: tl.constexpr,
    PRECISION: tl.constexpr,
):
    pid = tl.program_id(0)
    nm, nn = tl.cdiv(M, BM), tl.cdiv(N, BN)
    group_width = GROUP_M * nn
    group_id = pid // group_width
    first_m = group_id * GROUP_M
    group_size = tl.minimum(nm - first_m, GROUP_M)
    pm = first_m + (pid % group_width) % group_size
    pn = (pid % group_width) // group_size
    rows = pm * BM + tl.arange(0, BM)
    cols = pn * BN + tl.arange(0, BN)
    kk = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), tl.float32)
    for tile in tl.range(0, tl.cdiv(K, BK), num_stages=PIPE, warp_specialize=WS):
        k = tile * BK + kk
        a = tl.load(
            A + rows[:, None] * K + k[None, :], (rows[:, None] < M) & (k[None, :] < K), other=0
        )
        b = tl.load(
            B + k[:, None] * N + cols[None, :], (k[:, None] < K) & (cols[None, :] < N), other=0
        )
        acc = tl.dot(a, b, acc, input_precision=PRECISION)
    tl.store(C + rows[:, None] * N + cols[None, :], acc, (rows[:, None] < M) & (cols[None, :] < N))


@triton.jit
def tma_gemm(
    A_desc,
    B_desc,
    C,
    M,
    N,
    K,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    GROUP_M: tl.constexpr,
    PIPE: tl.constexpr,
    WS: tl.constexpr,
):
    pid = tl.program_id(0)
    nm, nn = tl.cdiv(M, BM), tl.cdiv(N, BN)
    group_width = GROUP_M * nn
    group_id = pid // group_width
    first_m = group_id * GROUP_M
    group_size = tl.minimum(nm - first_m, GROUP_M)
    pm = first_m + (pid % group_width) % group_size
    pn = (pid % group_width) // group_size
    acc = tl.zeros((BM, BN), tl.float32)
    for tile in tl.range(0, tl.cdiv(K, BK), num_stages=PIPE, warp_specialize=WS):
        # Tensor descriptors описывают boxes; TMA заполняет OOB нулями.
        a = A_desc.load([pm * BM, tile * BK])
        b = B_desc.load([tile * BK, pn * BN])
        acc = tl.dot(a, b, acc)
    rows = pm * BM + tl.arange(0, BM)
    cols = pn * BN + tl.arange(0, BN)
    tl.store(C + rows[:, None] * N + cols[None, :], acc, (rows[:, None] < M) & (cols[None, :] < N))


class TritonGemm:
    """Один runner = одна конфигурация. .last — последняя реальная специализация."""

    def __init__(
        self,
        mode='dot',
        bm=64,
        bn=64,
        bk=32,
        warps=4,
        stages=1,
        group_m=1,
        warp_specialize=False,
        precision='ieee',
    ):
        self.mode, self.bm, self.bn, self.bk = mode, bm, bn, bk
        self.warps, self.stages = warps, stages
        self.group_m, self.warp_specialize, self.precision = group_m, warp_specialize, precision
        self.last = None
        self._descriptors = {}

    def __call__(self, a, b):
        m, k = a.shape
        assert b.shape[0] == k
        n = b.shape[1]
        out = torch.empty((m, n), device=a.device, dtype=torch.float32)
        if self.mode == 'naive':
            self.last = naive_gemm[(triton.cdiv(m * n, 128),)](
                a, b, out, m, n, k, BLOCK=128, num_warps=4
            )
        else:
            args = (a, b)
            if self.mode == 'tma':
                key = (a.data_ptr(), b.data_ptr(), tuple(a.shape), tuple(b.shape), a.dtype)
                if key not in self._descriptors:
                    assert a.stride(0) * a.element_size() % 16 == 0
                    assert b.stride(0) * b.element_size() % 16 == 0
                    # Храним tensors вместе с descriptors: адреса остаются живыми.
                    self._descriptors[key] = (
                        a,
                        b,
                        TensorDescriptor.from_tensor(a, [self.bm, self.bk]),
                        TensorDescriptor.from_tensor(b, [self.bk, self.bn]),
                    )
                args = self._descriptors[key][2:]
            kernel = tma_gemm if self.mode == 'tma' else dot_gemm
            kwargs = dict(
                BM=self.bm,
                BN=self.bn,
                BK=self.bk,
                GROUP_M=self.group_m,
                PIPE=self.stages,
                WS=self.warp_specialize,
                num_warps=self.warps,
                num_stages=self.stages,
            )
            if self.mode != 'tma':
                kwargs['PRECISION'] = self.precision
            self.last = kernel[(triton.cdiv(m, self.bm) * triton.cdiv(n, self.bn),)](
                *args, out, m, n, k, **kwargs
            )
        return out
