"""High-level Triton ``tl.dot`` GEMM reference.

This is intentionally *not* lane-matched with the controlled CUDA/CuTe/Gluon
SIMT kernels.  It gives Triton freedom to choose layouts, shared-memory
staging and Tensor-Core operand handling for one conventional tiled GEMM.
``GROUP_M`` changes only CTA traversal order for possible L2 reuse.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

# Fixed algorithm tile, independent of the runtime M/N/K values.  The values
# are deliberately modest so the baseline works across all requested shapes;
# tuning the tile itself belongs to a separately labelled experiment.
BLOCK_M = 64
BLOCK_N = 64
BLOCK_K = 32
NUM_WARPS = 4


@triton.jit(
    # Keep logical sizes genuinely runtime values.  In particular, a tail
    # shape must not produce a value/divisibility-specialized kernel variant.
    do_not_specialize=("m", "n", "k"),
    do_not_specialize_on_alignment=("m", "n", "k"),
)
def _dot_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    m,
    n,
    k,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
    PIPE_STAGES: tl.constexpr,
    ALIGNED_KN: tl.constexpr,
):
    # This is deliberately a *guarded* compile-time fact.  ``launch`` selects
    # ALIGNED_KN only after checking the actual runtime dimensions; it is not
    # an unconditional hint that would make an odd-N/K input undefined.
    if ALIGNED_KN:
        tl.multiple_of(k, 8)
        tl.multiple_of(n, 8)
    pid = tl.program_id(axis=0)
    tiles_m = tl.cdiv(m, BLOCK_M)
    tiles_n = tl.cdiv(n, BLOCK_N)

    # Group several M-tiles for one N traversal.  This changes launch order,
    # not a per-lane memory layout, and is therefore kept as a separately
    # exposed scheduler parameter.
    group_width = GROUP_M * tiles_n
    group_id = pid // group_width
    first_m = group_id * GROUP_M
    group_size = tl.minimum(tiles_m - first_m, GROUP_M)
    pid_m = first_m + (pid % group_width) % group_size
    pid_n = (pid % group_width) // group_size

    rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offsets_k = tl.arange(0, BLOCK_K)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    # M/N/K remain runtime scalar arguments.  ``PIPE_STAGES`` only controls
    # Triton's compile-time scheduling/prefetch policy for this loop.
    for tile_k in tl.range(0, tl.cdiv(k, BLOCK_K), num_stages=PIPE_STAGES):
        kk = tile_k * BLOCK_K + offsets_k
        a = tl.load(
            a_ptr + rows[:, None] * k + kk[None, :],
            mask=(rows[:, None] < m) & (kk[None, :] < k),
            other=0.0,
        )
        b = tl.load(
            b_ptr + kk[:, None] * n + cols[None, :],
            mask=(kk[:, None] < k) & (cols[None, :] < n),
            other=0.0,
        )
        acc = tl.dot(a, b, acc)

    tl.store(
        c_ptr + rows[:, None] * n + cols[None, :],
        acc,
        mask=(rows[:, None] < m) & (cols[None, :] < n),
    )


# Populated after the first actual launch for each (stages, group_m) setting.
# Values are Triton's compiled-kernel handles and expose ``.asm``.
LAST_COMPILED: dict[tuple[int, int, bool], object] = {}


def launch(
    a,
    b,
    out,
    *,
    num_stages: int = 1,
    group_m: int = 1,
    alignment_proof: bool = True,
):
    """Schedule ``out = a @ b`` without allocating ``out``.

    ``a`` and ``b`` must be contiguous FP16 matrices of shapes ``(M,K)`` and
    ``(K,N)``; ``out`` must be contiguous FP32 ``(M,N)`` on the same CUDA
    device.  Python reads shapes only to form the grid; M/N/K are passed as
    ordinary runtime kernel parameters.  With the default
    ``alignment_proof=True``, a separate constexpr variant is selected only
    if the *actual* K and N are multiples of eight.  Set it to ``False`` to
    compare a deliberately unhinted compilation on an aligned problem.
    """
    if not (a.is_cuda and b.is_cuda and out.is_cuda):
        raise ValueError("a, b and out must be CUDA tensors")
    if a.ndim != 2 or b.ndim != 2 or out.ndim != 2:
        raise ValueError("a, b and out must all be rank-2 matrices")
    if a.dtype != torch.float16 or b.dtype != torch.float16:
        raise TypeError("tl.dot reference requires FP16 a and b")
    if out.dtype != torch.float32:
        raise TypeError("tl.dot reference requires FP32 out")
    if not (a.is_contiguous() and b.is_contiguous() and out.is_contiguous()):
        raise ValueError("tl.dot reference requires contiguous row-major tensors")
    m, k = a.shape
    if b.shape[0] != k:
        raise ValueError("a.shape[1] must equal b.shape[0]")
    n = b.shape[1]
    int32_max = (1 << 31) - 1
    if m <= 0 or n <= 0:
        raise ValueError("M and N must be positive (a zero-sized launch has no Triton grid)")
    if any(dim > int32_max for dim in (m, n, k)):
        raise ValueError("M, N and K must fit signed Int32")
    if any(tensor.numel() > int32_max for tensor in (a, b, out)):
        raise ValueError("all contiguous tensor storage sizes must fit signed Int32")
    if tuple(out.shape) != (m, n):
        raise ValueError("out must have shape (a.shape[0], b.shape[1])")
    if not (a.device == b.device == out.device):
        raise ValueError("a, b and out must be on one CUDA device")
    if num_stages < 1:
        raise ValueError("num_stages must be positive")
    if group_m < 1:
        raise ValueError("group_m must be positive")
    if not isinstance(alignment_proof, bool):
        raise TypeError("alignment_proof must be bool")

    # This boolean, rather than a particular dimension value, is the sole
    # extra specialization key.  K/N themselves retain the no-specialize ABI.
    aligned_kn = alignment_proof and (k % 8 == 0) and (n % 8 == 0)

    grid = (triton.cdiv(m, BLOCK_M) * triton.cdiv(n, BLOCK_N),)
    compiled = _dot_kernel[grid](
        a,
        b,
        out,
        m,
        n,
        k,
        BLOCK_M=BLOCK_M,
        BLOCK_N=BLOCK_N,
        BLOCK_K=BLOCK_K,
        GROUP_M=group_m,
        PIPE_STAGES=num_stages,
        ALIGNED_KN=aligned_kn,
        num_warps=NUM_WARPS,
        num_stages=num_stages,
    )
    LAST_COMPILED[(num_stages, group_m, aligned_kn)] = compiled
    return out


def last_asm(
    num_stages: int = 1,
    group_m: int = 1,
    *,
    aligned_kn: bool = True,
):
    """Return Triton's PTX/SASS map for an already launched configuration."""
    key = (num_stages, group_m, aligned_kn)
    if key not in LAST_COMPILED:
        raise RuntimeError(f"configuration {key} has not been launched")
    return LAST_COMPILED[key].asm
