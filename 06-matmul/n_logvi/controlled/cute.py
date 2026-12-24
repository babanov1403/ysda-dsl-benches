"""Matched CuTe DSL FP32 SIMT GEMM baselines.

This module deliberately mirrors ``controlled/config.py`` and the matching
CUDA/Gluon implementations.  It is not a CUTLASS Tensor Core GEMM: the point
is to compare the same SIMT algorithm and mapping across front ends.

All three entry points take flattened, contiguous row-major tensors and the
logical sizes explicitly.  ``m``, ``n`` and ``k`` are kernel arguments, not
compile-time tensor-shape specializations.  Tile constants are intentionally
compile-time constants because they determine the CTA shape and the static
shared/register allocation.
"""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
from cutlass import cute
from cutlass._mlir.dialects import nvvm as _nvvm
from cutlass.cutlass_dsl import dsl_user_op

# Keep these constants in lockstep with controlled/config.py.  They are local
# literals rather than importing a Python dataclass into device code.
_DIRECT_M = 16
_DIRECT_N = 16
_SHARED_M = 16
_SHARED_N = 16
_SHARED_K = 16
_REGISTER_M = 64
_REGISTER_N = 64
_REGISTER_K = 32
_REGISTER_TX = 32
_REGISTER_TY = 4
_REGISTER_TM = 16
_REGISTER_TN = 2


@cute.kernel
def _direct_kernel(
    a: cute.Tensor,
    b: cute.Tensor,
    c: cute.Tensor,
    m: cutlass.Int32,
    n: cutlass.Int32,
    k: cutlass.Int32,
):
    """16x16 CTA, one C value per thread, direct global-memory loads."""
    tx, ty, _ = cute.arch.thread_idx()
    bx, by, _ = cute.arch.block_idx()
    row = by * _DIRECT_M + ty
    col = bx * _DIRECT_N + tx

    # No CTA barrier is needed: this variant does not exchange values between
    # threads.  The bounds guard covers tails in M and N.
    if row < m and col < n:
        acc = cutlass.Float32(0.0)
        for kk in cutlass.range(cutlass.Int32(0), k, cutlass.Int32(1)):
            # math.fma asks the DSL for one round-to-nearest FP32 FMA; this is
            # intentionally not written as separate multiply and add.
            acc = cute.math.fma(a[row * k + kk], b[kk * n + col], acc)
        c[row * n + col] = acc


@cute.jit
def direct(
    a: cute.Tensor,
    b: cute.Tensor,
    c: cute.Tensor,
    m: cutlass.Int32,
    n: cutlass.Int32,
    k: cutlass.Int32,
    stream: cuda.CUstream,
):
    """Launch the matched direct-global 16x16 FP32 baseline."""
    _direct_kernel(a, b, c, m, n, k).launch(
        grid=(cute.ceil_div(n, _DIRECT_N), cute.ceil_div(m, _DIRECT_M), 1),
        block=(_DIRECT_N, _DIRECT_M, 1),
        stream=stream,
    )


@cute.kernel
def _shared_kernel(
    a: cute.Tensor,
    b: cute.Tensor,
    c: cute.Tensor,
    m: cutlass.Int32,
    n: cutlass.Int32,
    k: cutlass.Int32,
):
    """16x16x16 SIMT GEMM, plain row-major shared-memory staging."""
    tx, ty, _ = cute.arch.thread_idx()
    bx, by, _ = cute.arch.block_idx()
    row = by * _SHARED_M + ty
    col = bx * _SHARED_N + tx

    smem_a = cutlass.Array(
        cutlass.Float32,
        (_SHARED_M * _SHARED_K,),
        space=cutlass.AddressSpace.smem,
    )
    smem_b = cutlass.Array(
        cutlass.Float32,
        (_SHARED_K * _SHARED_N,),
        space=cutlass.AddressSpace.smem,
    )
    acc = cutlass.Float32(0.0)

    # Every thread reaches both CTA barriers on every iteration, including
    # tail CTAs.  A/B are zero-filled outside their logical matrices.
    for k0 in cutlass.range(cutlass.Int32(0), k, cutlass.Int32(_SHARED_K)):
        a_col = k0 + tx
        b_row = k0 + ty
        smem_a[ty * _SHARED_K + tx] = (
            a[row * k + a_col] if row < m and a_col < k else cutlass.Float32(0.0)
        )
        smem_b[ty * _SHARED_N + tx] = (
            b[b_row * n + col] if b_row < k and col < n else cutlass.Float32(0.0)
        )
        cute.arch.sync_threads()

        # BK is a compile-time tile parameter: fully unroll this short loop.
        for kk in cutlass.range_constexpr(_SHARED_K):
            acc = cute.math.fma(
                smem_a[ty * _SHARED_K + kk],
                smem_b[kk * _SHARED_N + tx],
                acc,
            )
        # Do not overwrite either shared tile before all CTA threads consumed
        # it in the current K iteration.
        cute.arch.sync_threads()

    if row < m and col < n:
        c[row * n + col] = acc


@cute.jit
def shared(
    a: cute.Tensor,
    b: cute.Tensor,
    c: cute.Tensor,
    m: cutlass.Int32,
    n: cutlass.Int32,
    k: cutlass.Int32,
    stream: cuda.CUstream,
):
    """Launch the matched 16x16x16 plain-SMEM FP32 baseline."""
    _shared_kernel(a, b, c, m, n, k).launch(
        grid=(cute.ceil_div(n, _SHARED_N), cute.ceil_div(m, _SHARED_M), 1),
        block=(_SHARED_N, _SHARED_M, 1),
        stream=stream,
    )


@cute.kernel
def _register_kernel(
    a: cute.Tensor,
    b: cute.Tensor,
    c: cute.Tensor,
    m: cutlass.Int32,
    n: cutlass.Int32,
    k: cutlass.Int32,
):
    """64x64x32 CTA, 16x2 FP32 register tile per 32x4 thread."""
    tx, ty, _ = cute.arch.thread_idx()
    bx, by, _ = cute.arch.block_idx()
    tid = ty * _REGISTER_TX + tx
    row0 = by * _REGISTER_M + ty
    col0 = bx * _REGISTER_N + tx

    smem_a = cutlass.Array(
        cutlass.Float32,
        (_REGISTER_M * _REGISTER_K,),
        space=cutlass.AddressSpace.smem,
    )
    smem_b = cutlass.Array(
        cutlass.Float32,
        (_REGISTER_K * _REGISTER_N,),
        space=cutlass.AddressSpace.smem,
    )
    # This statically sized rmem tensor represents precisely the 16x2 C
    # ownership defined in config.py.  Constant indexing below lets it lower
    # to scalar registers rather than a dynamically indexed local array.
    acc = cute.make_rmem_tensor((_REGISTER_TM, _REGISTER_TN), cutlass.Float32)
    for i in cutlass.range_constexpr(_REGISTER_TM):
        for j in cutlass.range_constexpr(_REGISTER_TN):
            acc[i, j] = cutlass.Float32(0.0)

    for k0 in cutlass.range(cutlass.Int32(0), k, cutlass.Int32(_REGISTER_K)):
        # p = tid + q * threads: identical flat cooperative-copy ownership to
        # the matching CUDA and Gluon kernels.  Each of 128 threads loads 16 A
        # and 16 B elements for the 64x32 and 32x64 tiles respectively.
        for q in cutlass.range_constexpr(
            (_REGISTER_M * _REGISTER_K) // (_REGISTER_TX * _REGISTER_TY)
        ):
            p = tid + q * (_REGISTER_TX * _REGISTER_TY)
            a_row = p // _REGISTER_K
            a_col = p % _REGISTER_K
            global_row = by * _REGISTER_M + a_row
            global_col = k0 + a_col
            smem_a[p] = (
                a[global_row * k + global_col]
                if global_row < m and global_col < k
                else cutlass.Float32(0.0)
            )

        for q in cutlass.range_constexpr(
            (_REGISTER_K * _REGISTER_N) // (_REGISTER_TX * _REGISTER_TY)
        ):
            p = tid + q * (_REGISTER_TX * _REGISTER_TY)
            b_row = p // _REGISTER_N
            b_col = p % _REGISTER_N
            global_row = k0 + b_row
            global_col = bx * _REGISTER_N + b_col
            smem_b[p] = (
                b[global_row * n + global_col]
                if global_row < k and global_col < n
                else cutlass.Float32(0.0)
            )

        cute.arch.sync_threads()
        for kk in cutlass.range_constexpr(_REGISTER_K):
            # Retain one A value and two B values while updating the 16x2
            # outer-product fragment.  Exact C ownership is
            # (row0+i*TY, col0+j*TX).
            b0 = smem_b[kk * _REGISTER_N + tx]
            b1 = smem_b[kk * _REGISTER_N + tx + _REGISTER_TX]
            for i in cutlass.range_constexpr(_REGISTER_TM):
                av = smem_a[(ty + i * _REGISTER_TY) * _REGISTER_K + kk]
                acc[i, 0] = cute.math.fma(av, b0, acc[i, 0])
                acc[i, 1] = cute.math.fma(av, b1, acc[i, 1])
        cute.arch.sync_threads()

    for i in cutlass.range_constexpr(_REGISTER_TM):
        row = row0 + i * _REGISTER_TY
        if row < m:
            for j in cutlass.range_constexpr(_REGISTER_TN):
                col = col0 + j * _REGISTER_TX
                if col < n:
                    c[row * n + col] = acc[i, j]


@cute.jit
def register(
    a: cute.Tensor,
    b: cute.Tensor,
    c: cute.Tensor,
    m: cutlass.Int32,
    n: cutlass.Int32,
    k: cutlass.Int32,
    stream: cuda.CUstream,
):
    """Launch the matched 64x64x32 register-tiled FP32 baseline."""
    _register_kernel(a, b, c, m, n, k).launch(
        grid=(cute.ceil_div(n, _REGISTER_N), cute.ceil_div(m, _REGISTER_M), 1),
        block=(_REGISTER_TX, _REGISTER_TY, 1),
        stream=stream,
    )


@dsl_user_op
def _cp_async_ca4_zfill(dst, src, src_size, *, loc=None, ip=None):
    """Emit legal 4-B ``cp.async.ca`` with runtime ``src_size`` 4 or 0.

    The installed ``CopyG2SOp`` verifier only accepts a dynamic source-size
    operand for 128-bit copies.  This direct installed NVVM DSL primitive is
    the equivalent legal 32-bit ISA operation; ``.cg`` is not legal at 4 B.
    """
    _nvvm.cp_async_shared_global(
        dst.to_llvm_ptr(),
        src.to_llvm_ptr(),
        4,
        _nvvm.LoadCacheModifierKind.CA,
        cp_size=src_size.ir_value(),
        loc=loc,
        ip=ip,
    )


@cute.jit
def _one_async_copy(atom, src, dst, src_index, dst_index, valid):
    """Issue one 4-B async copy with hardware zero-fill on a false predicate.

    ``atom`` stays in the helper signature to preserve the staging call graph,
    but is deliberately unused: the standard 32-bit atom cannot carry the
    required dynamic source-size operand.  False selects source index zero as
    a safe address and source-size zero, so it neither dereferences an OOB
    address nor leaves the destination shared element unchanged.
    """
    safe_src_index = cutlass.Int32(0)
    src_size = cutlass.Int32(0)
    if valid:
        safe_src_index = src_index
        src_size = cutlass.Int32(4)
    _cp_async_ca4_zfill(dst.data_ptr(dst_index), src.data_ptr(safe_src_index), src_size)


@cute.jit
def _issue_async_tile(
    atom4,
    atom16,
    a,
    b,
    smem_a,
    smem_b,
    tid,
    bx,
    by,
    k0,
    m,
    n,
    k,
    buffer,
    copy_bytes,
):
    """Cooperatively issue one 64x32 A and 32x64 B tile transfer.

    ``copy_bytes`` is a constexpr specialization (4 or 16).  The 16-byte
    path uses four-float packs when the source row pitch is 16-byte aligned.
    A tail pack remains a 16-byte instruction with hardware ``src_size=0``;
    only an unaligned pitch falls back to four 4-byte zero-fill copies.
    """
    tile_a = _REGISTER_M * _REGISTER_K
    tile_b = _REGISTER_K * _REGISTER_N
    base_a = buffer * tile_a
    base_b = buffer * tile_b
    a_view = cutlass.make_array_view(a)
    b_view = cutlass.make_array_view(b)

    if cutlass.const_expr(copy_bytes == 4):
        atom = atom4
        for q in cutlass.range_constexpr(tile_a // (_REGISTER_TX * _REGISTER_TY)):
            p = tid + q * (_REGISTER_TX * _REGISTER_TY)
            local_row = p // _REGISTER_K
            local_col = p % _REGISTER_K
            global_row = by * _REGISTER_M + local_row
            global_col = k0 + local_col
            _one_async_copy(
                atom,
                a_view,
                smem_a,
                global_row * k + global_col,
                base_a + p,
                global_row < m and global_col < k,
            )
        for q in cutlass.range_constexpr(tile_b // (_REGISTER_TX * _REGISTER_TY)):
            p = tid + q * (_REGISTER_TX * _REGISTER_TY)
            local_row = p // _REGISTER_N
            local_col = p % _REGISTER_N
            global_row = k0 + local_row
            global_col = bx * _REGISTER_N + local_col
            _one_async_copy(
                atom,
                b_view,
                smem_b,
                global_row * n + global_col,
                base_b + p,
                global_row < k and global_col < n,
            )
        return

    # 16-byte path.  A 16-byte copy accesses four contiguous FP32 values.  A
    # row start remains 16-byte aligned only if its leading dimension is a
    # multiple of four; otherwise individual elements must use cp.async 4B.
    for q in cutlass.range_constexpr((tile_a // 4) // (_REGISTER_TX * _REGISTER_TY)):
        pack = tid + q * (_REGISTER_TX * _REGISTER_TY)
        p = pack * 4
        local_row = p // _REGISTER_K
        local_col = p % _REGISTER_K
        global_row = by * _REGISTER_M + local_row
        global_col = k0 + local_col
        if (k % 4) == 0:
            valid = global_row < m and global_col + 3 < k
            safe_src_index = cutlass.Int32(0)
            if valid:
                safe_src_index = global_row * k + global_col
            src_ptr = cute.make_ptr(
                cutlass.Float32,
                a_view.data_ptr(safe_src_index).toint(),
                cutlass.AddressSpace.gmem,
                assumed_align=16,
            )
            dst_ptr = cute.make_ptr(
                cutlass.Float32,
                smem_a.data_ptr(base_a + p).toint(),
                cutlass.AddressSpace.smem,
                assumed_align=16,
            )
            src_pack = cute.make_tensor(src_ptr, cute.make_layout(4))
            dst_pack = cute.make_tensor(dst_ptr, cute.make_layout(4))
            mask = cute.make_rmem_tensor((4,), cutlass.Boolean)
            for lane in cutlass.range_constexpr(4):
                mask[lane] = valid
            cute.copy(atom16, src_pack, dst_pack, pred=mask)
        else:
            for lane in cutlass.range_constexpr(4):
                _one_async_copy(
                    atom4,
                    a_view,
                    smem_a,
                    global_row * k + global_col + lane,
                    base_a + p + lane,
                    global_row < m and global_col + lane < k,
                )

    for q in cutlass.range_constexpr((tile_b // 4) // (_REGISTER_TX * _REGISTER_TY)):
        pack = tid + q * (_REGISTER_TX * _REGISTER_TY)
        p = pack * 4
        local_row = p // _REGISTER_N
        local_col = p % _REGISTER_N
        global_row = k0 + local_row
        global_col = bx * _REGISTER_N + local_col
        if (n % 4) == 0:
            valid = global_row < k and global_col + 3 < n
            safe_src_index = cutlass.Int32(0)
            if valid:
                safe_src_index = global_row * n + global_col
            src_ptr = cute.make_ptr(
                cutlass.Float32,
                b_view.data_ptr(safe_src_index).toint(),
                cutlass.AddressSpace.gmem,
                assumed_align=16,
            )
            dst_ptr = cute.make_ptr(
                cutlass.Float32,
                smem_b.data_ptr(base_b + p).toint(),
                cutlass.AddressSpace.smem,
                assumed_align=16,
            )
            src_pack = cute.make_tensor(src_ptr, cute.make_layout(4))
            dst_pack = cute.make_tensor(dst_ptr, cute.make_layout(4))
            mask = cute.make_rmem_tensor((4,), cutlass.Boolean)
            for lane in cutlass.range_constexpr(4):
                mask[lane] = valid
            cute.copy(atom16, src_pack, dst_pack, pred=mask)
        else:
            for lane in cutlass.range_constexpr(4):
                _one_async_copy(
                    atom4,
                    b_view,
                    smem_b,
                    global_row * n + global_col + lane,
                    base_b + p + lane,
                    global_row < k and global_col + lane < n,
                )


@cute.jit
def _async_compute_tile(acc, smem_a, smem_b, tx, ty, buffer):
    """Compute one register-tiled K=32 outer-product from a shared buffer."""
    base_a = buffer * (_REGISTER_M * _REGISTER_K)
    base_b = buffer * (_REGISTER_K * _REGISTER_N)
    for kk in cutlass.range_constexpr(_REGISTER_K):
        b0 = smem_b[base_b + kk * _REGISTER_N + tx]
        b1 = smem_b[base_b + kk * _REGISTER_N + tx + _REGISTER_TX]
        for i in cutlass.range_constexpr(_REGISTER_TM):
            av = smem_a[base_a + (ty + i * _REGISTER_TY) * _REGISTER_K + kk]
            acc[i, 0] = cute.math.fma(av, b0, acc[i, 0])
            acc[i, 1] = cute.math.fma(av, b1, acc[i, 1])


@cute.kernel
def _async_register_kernel(
    a: cute.Tensor,
    b: cute.Tensor,
    c: cute.Tensor,
    m: cutlass.Int32,
    n: cutlass.Int32,
    k: cutlass.Int32,
    copy_bytes: cutlass.Constexpr,
    pipelined: cutlass.Constexpr,
):
    """64x64x32 register-tiled GEMM with non-bulk ``cp.async`` G2S loads."""
    tx, ty, _ = cute.arch.thread_idx()
    bx, by, _ = cute.arch.block_idx()
    tid = ty * _REGISTER_TX + tx
    row0 = by * _REGISTER_M + ty
    col0 = bx * _REGISTER_N + tx
    stages = 2 if cutlass.const_expr(pipelined) else 1
    smem_a = cutlass.Array(
        cutlass.Float32,
        (stages * _REGISTER_M * _REGISTER_K,),
        space=cutlass.AddressSpace.smem,
        alignment=16,
    )
    smem_b = cutlass.Array(
        cutlass.Float32,
        (stages * _REGISTER_K * _REGISTER_N,),
        space=cutlass.AddressSpace.smem,
        alignment=16,
    )
    atom4 = cute.make_copy_atom(
        cute.nvgpu.cpasync.CopyG2SOp(), cutlass.Float32, num_bits_per_copy=32
    )
    atom16 = cute.make_copy_atom(
        cute.nvgpu.cpasync.CopyG2SOp(cache_mode=cute.nvgpu.LoadCacheMode.GLOBAL),
        cutlass.Float32,
        num_bits_per_copy=128,
    )
    acc = cute.make_rmem_tensor((_REGISTER_TM, _REGISTER_TN), cutlass.Float32)
    for i in cutlass.range_constexpr(_REGISTER_TM):
        for j in cutlass.range_constexpr(_REGISTER_TN):
            acc[i, j] = cutlass.Float32(0.0)

    if cutlass.const_expr(not pipelined):
        for k0 in cutlass.range(cutlass.Int32(0), k, cutlass.Int32(_REGISTER_K)):
            _issue_async_tile(
                atom4, atom16, a, b, smem_a, smem_b, tid, bx, by, k0, m, n, k, 0, copy_bytes
            )
            cute.arch.cp_async_commit_group()
            cute.arch.cp_async_wait_group(0)
            cute.arch.sync_threads()
            _async_compute_tile(acc, smem_a, smem_b, tx, ty, 0)
            cute.arch.sync_threads()
    else:
        # Prologue: make tile 0 in buffer 0 pending.  In each loop body we
        # wait only when its buffer is about to be consumed, then issue tile
        # i+1 into the other buffer before computing tile i.
        if k > 0:
            k0 = cutlass.Int32(0)
            _issue_async_tile(
                atom4, atom16, a, b, smem_a, smem_b, tid, bx, by, k0, m, n, k, 0, copy_bytes
            )
            cute.arch.cp_async_commit_group()
        current = cutlass.Int32(0)
        for k0 in cutlass.range(cutlass.Int32(0), k, cutlass.Int32(_REGISTER_K)):
            cute.arch.cp_async_wait_group(0)
            cute.arch.sync_threads()
            next_k0 = k0 + _REGISTER_K
            next_buffer = cutlass.Int32(1) - current
            if next_k0 < k:
                _issue_async_tile(
                    atom4,
                    atom16,
                    a,
                    b,
                    smem_a,
                    smem_b,
                    tid,
                    bx,
                    by,
                    next_k0,
                    m,
                    n,
                    k,
                    next_buffer,
                    copy_bytes,
                )
                cute.arch.cp_async_commit_group()
            _async_compute_tile(acc, smem_a, smem_b, tx, ty, current)
            # This protects the current buffer from re-use on the following
            # iteration.  The next buffer's transfer continues in parallel.
            cute.arch.sync_threads()
            current = next_buffer

    for i in cutlass.range_constexpr(_REGISTER_TM):
        row = row0 + i * _REGISTER_TY
        if row < m:
            for j in cutlass.range_constexpr(_REGISTER_TN):
                col = col0 + j * _REGISTER_TX
                if col < n:
                    c[row * n + col] = acc[i, j]


@cute.jit
def cp_async4_wait(
    a: cute.Tensor,
    b: cute.Tensor,
    c: cute.Tensor,
    m: cutlass.Int32,
    n: cutlass.Int32,
    k: cutlass.Int32,
    stream: cuda.CUstream,
):
    _async_register_kernel(a, b, c, m, n, k, 4, False).launch(
        grid=(cute.ceil_div(n, _REGISTER_N), cute.ceil_div(m, _REGISTER_M), 1),
        block=(_REGISTER_TX, _REGISTER_TY, 1),
        stream=stream,
    )


@cute.jit
def cp_async4_pipeline(
    a: cute.Tensor,
    b: cute.Tensor,
    c: cute.Tensor,
    m: cutlass.Int32,
    n: cutlass.Int32,
    k: cutlass.Int32,
    stream: cuda.CUstream,
):
    _async_register_kernel(a, b, c, m, n, k, 4, True).launch(
        grid=(cute.ceil_div(n, _REGISTER_N), cute.ceil_div(m, _REGISTER_M), 1),
        block=(_REGISTER_TX, _REGISTER_TY, 1),
        stream=stream,
    )


@cute.jit
def cp_async16_wait(
    a: cute.Tensor,
    b: cute.Tensor,
    c: cute.Tensor,
    m: cutlass.Int32,
    n: cutlass.Int32,
    k: cutlass.Int32,
    stream: cuda.CUstream,
):
    _async_register_kernel(a, b, c, m, n, k, 16, False).launch(
        grid=(cute.ceil_div(n, _REGISTER_N), cute.ceil_div(m, _REGISTER_M), 1),
        block=(_REGISTER_TX, _REGISTER_TY, 1),
        stream=stream,
    )


@cute.jit
def cp_async16_pipeline(
    a: cute.Tensor,
    b: cute.Tensor,
    c: cute.Tensor,
    m: cutlass.Int32,
    n: cutlass.Int32,
    k: cutlass.Int32,
    stream: cuda.CUstream,
):
    _async_register_kernel(a, b, c, m, n, k, 16, True).launch(
        grid=(cute.ceil_div(n, _REGISTER_N), cute.ceil_div(m, _REGISTER_M), 1),
        block=(_REGISTER_TX, _REGISTER_TY, 1),
        stream=stream,
    )


VARIANTS = {
    "direct": direct,
    "shared": shared,
    "register": register,
    "cp_async4_wait": cp_async4_wait,
    "cp_async4_pipeline": cp_async4_pipeline,
    "cp_async16_wait": cp_async16_wait,
    "cp_async16_pipeline": cp_async16_pipeline,
    # Stage names shared with the controlled CUDA/Gluon harness.  Keep the
    # longer CuTe names above as stable backwards-compatible aliases.
    "async4_wait": cp_async4_wait,
    "async4_pipeline": cp_async4_pipeline,
    "async16_wait": cp_async16_wait,
    "async16_pipeline": cp_async16_pipeline,
}
