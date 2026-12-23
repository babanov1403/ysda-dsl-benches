"""CuTe FP16 Tensor-Core GEMM matched to the controlled CUDA mapping.

Four warps of a 32x4 CTA form a 2x2 grid of ``mma.sync.m16n8k16``
subtiles.  A/B are FP16, C accumulates and is stored as FP32.
"""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
from cutlass import cute

_BM, _BN, _BK = 32, 16, 16
_TX, _TY = 32, 4
_THREADS = _TX * _TY


@cute.kernel
def _tensor_kernel(
    a: cute.Tensor,
    b: cute.Tensor,
    c: cute.Tensor,
    m: cutlass.Int32,
    n: cutlass.Int32,
    k: cutlass.Int32,
):
    tx, ty, _ = cute.arch.thread_idx()
    bx, by, _ = cute.arch.block_idx()
    tid = ty * _TX + tx
    tile_row, tile_col = by * _BM, bx * _BN

    smem_a = cutlass.Array(
        cutlass.Float16, (_BM * _BK,), space=cutlass.AddressSpace.smem, alignment=16
    )
    smem_b = cutlass.Array(
        cutlass.Float16, (_BK * _BN,), space=cutlass.AddressSpace.smem, alignment=16
    )
    av, bv, cv = (cutlass.make_array_view(x) for x in (a, b, c))

    # Logical A is (M,K) row-major.  Logical B is (N,K) column-major, backed
    # by physical row-major B[K,N].  This is mma.sync.row.col's convention.
    # Array allocation is 16-byte aligned; restate that static fact on the
    # pointer type because ldmatrix requires a 128-bit-aligned source.
    s_a_ptr = cute.make_ptr(
        cutlass.Float16, smem_a.data_ptr().toint(), cutlass.AddressSpace.smem, assumed_align=16
    )
    s_b_ptr = cute.make_ptr(
        cutlass.Float16, smem_b.data_ptr().toint(), cutlass.AddressSpace.smem, assumed_align=16
    )
    s_a = cute.make_tensor(s_a_ptr, cute.make_layout((_BM, _BK), stride=(_BK, 1)))
    s_b = cute.make_tensor(s_b_ptr, cute.make_layout((_BN, _BK), stride=(1, _BN)))
    c_tile = cute.make_tensor(
        cv.data_ptr(tile_row * n + tile_col), cute.make_layout((_BM, _BN), stride=(n, 1))
    )

    mma_op = cute.nvgpu.warp.MmaF16BF16Op(cutlass.Float16, cutlass.Float32, (16, 8, 16))
    # CuTe's native (2, 2, 1) atom layout is M-fast.  Preserve its standard
    # ldmatrix fragment layout, but map physical warp ty to the corresponding
    # logical id so physical ownership is N-fast: wm=ty//2, wn=ty%2.
    # Cooperative staging deliberately continues to use the original tid.
    tiled_mma = cute.make_tiled_mma(mma_op, (2, 2, 1), permutation_mnk=(_BM, _BN, _BK))
    mma_warp = (ty & 1) * 2 + ty // 2
    mma_tid = mma_warp * _TX + tx
    thr_mma = tiled_mma.get_slice(mma_tid)
    t_cs_a, t_cs_b = thr_mma.partition_A(s_a), thr_mma.partition_B(s_b)
    t_cg_c = thr_mma.partition_C(c_tile)
    # Identity coordinates have the same per-lane layout as the C fragment.
    # They make each boundary store predicate explicit without a separate CTA.
    t_cc_c = thr_mma.partition_C(cute.make_identity_tensor((_BM, _BN)))
    t_cr_a = tiled_mma.make_fragment_A(t_cs_a)
    t_cr_b = tiled_mma.make_fragment_B(t_cs_b)
    t_cr_c = tiled_mma.make_fragment_C(t_cg_c)
    t_cr_c.fill(cutlass.Float32(0.0))

    # Native CuTe copy atoms generate ldmatrix.x4 (A) and ldmatrix.x2.trans
    # (B).  The tiled-MMA partition induces the standard address mapping:
    # A=(wm*16+lane%16, (lane//16)*8), B=(lane%16, wn*8).
    ldmatrix_a = cute.make_tiled_copy_A(
        cute.make_copy_atom(
            cute.nvgpu.warp.LdMatrix8x8x16bOp(transpose=False, num_matrices=4), cutlass.Float16
        ),
        tiled_mma,
    )
    ldmatrix_b = cute.make_tiled_copy_B(
        cute.make_copy_atom(
            cute.nvgpu.warp.LdMatrix8x8x16bOp(transpose=True, num_matrices=2), cutlass.Float16
        ),
        tiled_mma,
    )
    t_cs_a_ld = ldmatrix_a.get_slice(mma_tid).partition_S(s_a)
    t_cs_b_ld = ldmatrix_b.get_slice(mma_tid).partition_S(s_b)
    t_cr_a_ld = ldmatrix_a.get_slice(mma_tid).retile(t_cr_a)
    t_cr_b_ld = ldmatrix_b.get_slice(mma_tid).retile(t_cr_b)

    for k0 in cutlass.range(cutlass.Int32(0), k, cutlass.Int32(_BK)):
        # Flat cooperative p=tid+q*128 loading, identical to CUDA contract.
        for q in cutlass.range_constexpr((_BM * _BK) // _THREADS):
            p = tid + q * _THREADS
            lr, lc = p // _BK, p % _BK
            gk = k0 + lc
            grow = tile_row + lr
            smem_a[p] = av[grow * k + gk] if grow < m and gk < k else cutlass.Float16(0.0)
        for q in cutlass.range_constexpr((_BK * _BN) // _THREADS):
            p = tid + q * _THREADS
            lr, lc = p // _BN, p % _BN
            gk = k0 + lr
            gcol = tile_col + lc
            smem_b[p] = bv[gk * n + gcol] if gk < k and gcol < n else cutlass.Float16(0.0)
        cute.arch.sync_threads()
        cute.copy(ldmatrix_a, t_cs_a_ld, t_cr_a_ld)
        cute.copy(ldmatrix_b, t_cs_b_ld, t_cr_b_ld)
        cute.gemm(tiled_mma, t_cr_c, t_cr_a, t_cr_b, t_cr_c)
        cute.arch.sync_threads()

    for i in cutlass.range_constexpr(cute.size(t_cr_c)):
        coord = t_cc_c[i]
        row, col = tile_row + coord[0], tile_col + coord[1]
        if row < m and col < n:
            cv[row * n + col] = t_cr_c[i]


@cute.jit
def tensor_mma(
    a: cute.Tensor,
    b: cute.Tensor,
    c: cute.Tensor,
    m: cutlass.Int32,
    n: cutlass.Int32,
    k: cutlass.Int32,
    stream: cuda.CUstream,
):
    _tensor_kernel(a, b, c, m, n, k).launch(
        grid=(cute.ceil_div(n, _BN), cute.ceil_div(m, _BM), 1), block=(_TX, _TY, 1), stream=stream
    )


VARIANTS = {"tensor_mma": tensor_mma}
