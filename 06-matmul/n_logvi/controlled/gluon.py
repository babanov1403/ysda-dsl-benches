"""Matched FP32 SIMT GEMM baselines written with Triton Gluon.

This module intentionally does *not* use ``gl.dot``: every multiply-add is a
regular FP32 ``gl.fma``.  The three entry points mirror ``controlled/config``
and the CUDA/CuTe implementations exactly:

``direct``
    16x16 output tile; one output and one scalar K loop per thread.
``shared``
    The same CTA mapping with 16x16x16 plain shared-memory staging.
``register``
    64x64x32 tile, 128 threads, and a 16x2 FP32 accumulator tile per thread.

M, N and K are runtime ``int32`` arguments.  Tile sizes and distributed
layouts are compile-time constants, which is the intended Gluon split between
runtime problem sizes and a selected kernel configuration.
"""

from __future__ import annotations

import torch
import triton
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.nvidia.ampere import async_copy

# 16 rows x 16 columns = eight warps.  x / the last logical dimension changes
# fastest, so lanes 0..15 cover consecutive columns in a row.
_TILE_16_LAYOUT = gl.BlockedLayout(
    size_per_thread=[1, 1],
    threads_per_warp=[2, 16],
    warps_per_cta=[8, 1],
    order=[1, 0],
)
_TILE_16_SHARED = gl.SwizzledSharedLayout(vec=1, per_phase=1, max_phase=1, order=[1, 0])
_FLAT_256_LAYOUT = gl.BlockedLayout(
    size_per_thread=[1], threads_per_warp=[32], warps_per_cta=[8], order=[0]
)

# 64x64 output tile: the base CTA shape is 4x32 (four warps); Gluon repeats
# that base layout while materialising the 64x64 logical tensor.  Therefore a
# thread with (warp, lane) owns (warp + i*4, lane + j*32), i=0..15, j=0..1.
# ``size_per_thread`` must stay [1,1]: putting [16,2] here would instead make
# the contiguous ownership be (16*warp+i, 2*lane+j), a different mapping.
_TILE_64_LAYOUT = gl.BlockedLayout(
    size_per_thread=[1, 1],
    threads_per_warp=[1, 32],
    warps_per_cta=[4, 1],
    order=[1, 0],
)
_FLAT_2048_LAYOUT = gl.BlockedLayout(
    size_per_thread=[1],
    threads_per_warp=[32],
    warps_per_cta=[4],
    order=[0],
)
# Same 128-thread CTA and 2048-element A/B tiles as ``register_kernel``.
# The vector form maps p = 4*tid + q*512, therefore four adjacent FP32 values
# are available to each cp.async instruction without changing C ownership.
_FLAT_2048_X4_LAYOUT = gl.BlockedLayout(
    size_per_thread=[4], threads_per_warp=[32], warps_per_cta=[4], order=[0]
)
_TILE_64_SHARED = gl.SwizzledSharedLayout(vec=1, per_phase=1, max_phase=1, order=[1, 0])
# Still physical row-major (max_phase=1 disables XOR), but advertises a
# four-FP32 contiguous shared-memory vector to the async-copy lowering.
_TILE_64_SHARED_X4 = gl.SwizzledSharedLayout(vec=4, per_phase=1, max_phase=1, order=[1, 0])


@gluon.jit(do_not_specialize=['m', 'n', 'k'], do_not_specialize_on_alignment=['m', 'n', 'k'])
def direct_kernel(a_ptr, b_ptr, c_ptr, m, n, k):
    """One 16x16 CTA, one FP32 accumulator per thread, no shared memory."""
    pid_n = gl.program_id(0)
    pid_m = gl.program_id(1)
    # Keep the baseline deliberately literal: one flat lane maps to exactly one
    # output.  Consequently threads with a common row/column issue the same A
    # or B request just as in the matched CUDA and CuTe direct kernels.
    p = gl.arange(0, 256, _FLAT_256_LAYOUT)
    rows = pid_m * 16 + p // 16
    cols = pid_n * 16 + p - (p // 16) * 16

    acc = gl.full([256], 0.0, gl.float32, _FLAT_256_LAYOUT)
    valid = (rows < m) & (cols < n)
    kk = 0
    while kk < k:
        av = gl.load(a_ptr + rows * k + kk, mask=valid, other=0.0)
        bv = gl.load(b_ptr + kk * n + cols, mask=valid, other=0.0)
        acc = gl.fma(av, bv, acc)
        kk += 1

    gl.store(c_ptr + rows * n + cols, acc, mask=valid)


@gluon.jit(do_not_specialize=['m', 'n', 'k'], do_not_specialize_on_alignment=['m', 'n', 'k'])
def shared_kernel(a_ptr, b_ptr, c_ptr, m, n, k):
    """16x16x16 SIMT GEMM with plain, unswizzled shared memory."""
    pid_n = gl.program_id(0)
    pid_m = gl.program_id(1)
    rows = pid_m * 16 + gl.arange(0, 16, gl.SliceLayout(1, _TILE_16_LAYOUT))
    cols = pid_n * 16 + gl.arange(0, 16, gl.SliceLayout(0, _TILE_16_LAYOUT))
    row_grid = gl.expand_dims(rows, 1)
    col_grid = gl.expand_dims(cols, 0)

    a_shared = gl.allocate_shared_memory(gl.float32, [16, 16], _TILE_16_SHARED)
    b_shared = gl.allocate_shared_memory(gl.float32, [16, 16], _TILE_16_SHARED)
    acc = gl.full([16, 16], 0.0, gl.float32, _TILE_16_LAYOUT)

    k0 = 0
    while k0 < k:
        # The two one-dimensional views intentionally have different layouts:
        # A's K axis is the second / column axis, B's K axis is its first /
        # row axis.  This keeps the outer products layout-compatible.
        k_cols = gl.arange(0, 16, gl.SliceLayout(0, _TILE_16_LAYOUT))
        k_rows = gl.arange(0, 16, gl.SliceLayout(1, _TILE_16_LAYOUT))
        # A/B use the same CTA ownership as C.  These are coalesced along the
        # last logical dimension and fill every shared element once.
        a_offsets = row_grid * k + gl.expand_dims(k0 + k_cols, 0)
        b_offsets = gl.expand_dims(k0 + k_rows, 1) * n + col_grid
        a_values = gl.load(
            a_ptr + a_offsets,
            mask=(row_grid < m) & (gl.expand_dims(k0 + k_cols, 0) < k),
            other=0.0,
        )
        b_values = gl.load(
            b_ptr + b_offsets,
            mask=(gl.expand_dims(k0 + k_rows, 1) < k) & (col_grid < n),
            other=0.0,
        )
        a_shared.store(a_values)
        b_shared.store(b_values)
        gl.barrier()

        # ``index`` on a permuted shared descriptor is not supported by the
        # Gluon version pinned by this project (it leaves an invalid rank-2
        # layout for a rank-1 descriptor).  ``gather`` expresses the identical
        # logical operation: select K=local_kk in A's second and B's first
        # dimension, then broadcast along the other output dimension.
        for local_kk in range(16):
            which_k = gl.full([16, 16], local_kk, gl.int32, _TILE_16_LAYOUT)
            av = a_shared.gather(which_k, axis=1)
            bv = b_shared.gather(which_k, axis=0)
            acc = gl.fma(av, bv, acc)
        gl.barrier()
        k0 += 16

    out = row_grid * n + col_grid
    valid = (row_grid < m) & (col_grid < n)
    gl.store(c_ptr + out, acc, mask=valid)


@gluon.jit(do_not_specialize=['m', 'n', 'k'], do_not_specialize_on_alignment=['m', 'n', 'k'])
def register_kernel(a_ptr, b_ptr, c_ptr, m, n, k):
    """64x64x32 shared + register-tiled SIMT GEMM (no MMA/Tensor Cores)."""
    pid_n = gl.program_id(0)
    pid_m = gl.program_id(1)
    rows = pid_m * 64 + gl.arange(0, 64, gl.SliceLayout(1, _TILE_64_LAYOUT))
    cols = pid_n * 64 + gl.arange(0, 64, gl.SliceLayout(0, _TILE_64_LAYOUT))
    row_grid = gl.expand_dims(rows, 1)
    col_grid = gl.expand_dims(cols, 0)

    a_shared = gl.allocate_shared_memory(gl.float32, [64, 32], _TILE_64_SHARED)
    b_shared = gl.allocate_shared_memory(gl.float32, [32, 64], _TILE_64_SHARED)
    acc = gl.full([64, 64], 0.0, gl.float32, _TILE_64_LAYOUT)

    # One flat distributed tensor is the explicit cooperative-copy contract:
    # p = tid + q*128.  It covers each 2048-element source tile exactly once.
    p = gl.arange(0, 2048, _FLAT_2048_LAYOUT)
    a_row = p // 32
    a_col = p - a_row * 32
    b_row = p // 64
    b_col = p - b_row * 64

    k0 = 0
    while k0 < k:
        a_values = gl.load(
            a_ptr + (pid_m * 64 + a_row) * k + k0 + a_col,
            mask=((pid_m * 64 + a_row) < m) & ((k0 + a_col) < k),
            other=0.0,
        )
        b_values = gl.load(
            b_ptr + (k0 + b_row) * n + pid_n * 64 + b_col,
            mask=((k0 + b_row) < k) & ((pid_n * 64 + b_col) < n),
            other=0.0,
        )
        a_shared.reshape([2048]).store(a_values)
        b_shared.reshape([2048]).store(b_values)
        gl.barrier()

        for local_kk in range(32):
            which_k = gl.full([64, 64], local_kk, gl.int32, _TILE_64_LAYOUT)
            av = a_shared.gather(which_k, axis=1)
            bv = b_shared.gather(which_k, axis=0)
            acc = gl.fma(av, bv, acc)
        gl.barrier()
        k0 += 32

    out = row_grid * n + col_grid
    valid = (row_grid < m) & (col_grid < n)
    gl.store(c_ptr + out, acc, mask=valid)


@gluon.jit
def _async_register_wait_impl(
    a_ptr,
    b_ptr,
    c_ptr,
    m,
    n,
    k,
    copy_layout: gl.constexpr,
    shared_layout: gl.constexpr,
    aligned_row_stride: gl.constexpr,
):
    """One-buffer cp.async version of the 64x64x32 register baseline."""
    # These are scalar facts guarded by the caller's uniform runtime branch.
    # They are not a claim about arbitrary vector offsets or a hidden shape
    # specialization: only row strides K/N are proven multiples of four.
    if aligned_row_stride:
        # Preserve the guarded fact as an explicit SSA operation. A hint on
        # the original scalar argument alone is lost by this compiler path.
        # These are identities because the caller checked K%4 == N%4 == 0.
        k = (k // 4) * 4
        n = (n // 4) * 4
        k = gl.multiple_of(k, 4)
        n = gl.multiple_of(n, 4)

    pid_n = gl.program_id(0)
    pid_m = gl.program_id(1)
    rows = pid_m * 64 + gl.arange(0, 64, gl.SliceLayout(1, _TILE_64_LAYOUT))
    cols = pid_n * 64 + gl.arange(0, 64, gl.SliceLayout(0, _TILE_64_LAYOUT))
    row_grid = gl.expand_dims(rows, 1)
    col_grid = gl.expand_dims(cols, 0)
    a_shared = gl.allocate_shared_memory(gl.float32, [64, 32], shared_layout)
    b_shared = gl.allocate_shared_memory(gl.float32, [32, 64], shared_layout)
    a_flat = a_shared.reshape([2048])
    b_flat = b_shared.reshape([2048])
    p = gl.arange(0, 2048, copy_layout)
    a_row = p // 32
    a_col = p - a_row * 32
    b_row = p // 64
    b_col = p - b_row * 64
    acc = gl.full([64, 64], 0.0, gl.float32, _TILE_64_LAYOUT)

    k0 = 0
    while k0 < k:
        if aligned_row_stride:
            # Loop invariant: this K loop advances exactly by BK=32.
            k0 = gl.multiple_of(k0, 32)
        # In this Gluon lowering the predicated cp.async has a dynamic
        # ``src_size`` operand.  A false lane supplies zero source bytes, so
        # hardware zero-fills the destination exactly like CUDA cp.async
        # src_size=0; no synchronous whole-tile zero store is needed.
        async_copy.async_copy_global_to_shared(
            a_flat,
            a_ptr + (pid_m * 64 + a_row) * k + k0 + a_col,
            mask=((pid_m * 64 + a_row) < m) & ((k0 + a_col) < k),
            cache_modifier=".cg" if aligned_row_stride else ".ca",
        )
        async_copy.async_copy_global_to_shared(
            b_flat,
            b_ptr + (k0 + b_row) * n + pid_n * 64 + b_col,
            mask=((k0 + b_row) < k) & ((pid_n * 64 + b_col) < n),
            cache_modifier=".cg" if aligned_row_stride else ".ca",
        )
        async_copy.commit_group()
        async_copy.wait_group(0)
        gl.barrier()
        for local_kk in range(32):
            which_k = gl.full([64, 64], local_kk, gl.int32, _TILE_64_LAYOUT)
            acc = gl.fma(a_shared.gather(which_k, axis=1), b_shared.gather(which_k, axis=0), acc)
        gl.barrier()
        k0 += 32

    gl.store(c_ptr + row_grid * n + col_grid, acc, mask=(row_grid < m) & (col_grid < n))


@gluon.jit(do_not_specialize=['m', 'n', 'k'], do_not_specialize_on_alignment=['m', 'n', 'k'])
def async4_wait_kernel(a_ptr, b_ptr, c_ptr, m, n, k):
    """Register baseline with p=tid+q*128, expected cp.async 4-byte form."""
    _async_register_wait_impl(
        a_ptr,
        b_ptr,
        c_ptr,
        m,
        n,
        k,
        _FLAT_2048_LAYOUT,
        _TILE_64_SHARED,
        False,
    )


@gluon.jit(do_not_specialize=['m', 'n', 'k'], do_not_specialize_on_alignment=['m', 'n', 'k'])
def async16_wait_kernel(a_ptr, b_ptr, c_ptr, m, n, k):
    """Per-operand 16-B-or-4-B copy, with one X4 ownership map."""
    _async16_wait_per_operand_impl(a_ptr, b_ptr, c_ptr, m, n, k)


@gluon.jit
def _async_load_register_tile(
    a_shared,
    b_shared,
    a_ptr,
    b_ptr,
    pid_m,
    pid_n,
    m,
    n,
    k,
    k0,
    copy_layout: gl.constexpr,
    aligned_row_stride: gl.constexpr,
):
    """Issue, but do not commit, one 64x32 + 32x64 cp.async tile pair."""
    # The first prefetch passes Python literal 0; make it an SSA scalar before
    # applying the runtime alignment annotation used by later loop-carried k0.
    k0 = k0 + pid_m * 0
    if aligned_row_stride:
        k0 = gl.multiple_of(k0, 32)
    p = gl.arange(0, 2048, copy_layout)
    a_row = p // 32
    a_col = p - a_row * 32
    b_row = p // 64
    b_col = p - b_row * 64
    async_copy.async_copy_global_to_shared(
        a_shared.reshape([2048]),
        a_ptr + (pid_m * 64 + a_row) * k + k0 + a_col,
        mask=((pid_m * 64 + a_row) < m) & ((k0 + a_col) < k),
        cache_modifier=".cg" if aligned_row_stride else ".ca",
    )
    async_copy.async_copy_global_to_shared(
        b_shared.reshape([2048]),
        b_ptr + (k0 + b_row) * n + pid_n * 64 + b_col,
        mask=((k0 + b_row) < k) & ((pid_n * 64 + b_col) < n),
        cache_modifier=".cg" if aligned_row_stride else ".ca",
    )


@gluon.jit
def _async_compute_register_tile(acc, a_shared, b_shared):
    for local_kk in range(32):
        which_k = gl.full([64, 64], local_kk, gl.int32, _TILE_64_LAYOUT)
        acc = gl.fma(a_shared.gather(which_k, axis=1), b_shared.gather(which_k, axis=0), acc)
    return acc


@gluon.jit
def _async_register_pipeline_impl(
    a_ptr,
    b_ptr,
    c_ptr,
    m,
    n,
    k,
    copy_layout: gl.constexpr,
    shared_layout: gl.constexpr,
    aligned_row_stride: gl.constexpr,
):
    if aligned_row_stride:
        k = (k // 4) * 4
        n = (n // 4) * 4
        k = gl.multiple_of(k, 4)
        n = gl.multiple_of(n, 4)
    pid_n = gl.program_id(0)
    pid_m = gl.program_id(1)
    rows = pid_m * 64 + gl.arange(0, 64, gl.SliceLayout(1, _TILE_64_LAYOUT))
    cols = pid_n * 64 + gl.arange(0, 64, gl.SliceLayout(0, _TILE_64_LAYOUT))
    a0 = gl.allocate_shared_memory(gl.float32, [64, 32], shared_layout)
    b0 = gl.allocate_shared_memory(gl.float32, [32, 64], shared_layout)
    a1 = gl.allocate_shared_memory(gl.float32, [64, 32], shared_layout)
    b1 = gl.allocate_shared_memory(gl.float32, [32, 64], shared_layout)
    acc = gl.full([64, 64], 0.0, gl.float32, _TILE_64_LAYOUT)

    if k > 0:
        _async_load_register_tile(
            a0, b0, a_ptr, b_ptr, pid_m, pid_n, m, n, k, 0, copy_layout, aligned_row_stride
        )
        async_copy.commit_group()
    k0 = 0
    while k0 < k:
        async_copy.wait_group(0)
        gl.barrier()
        next_k = k0 + 32
        if next_k < k:
            _async_load_register_tile(
                a1, b1, a_ptr, b_ptr, pid_m, pid_n, m, n, k, next_k, copy_layout, aligned_row_stride
            )
            async_copy.commit_group()
        acc = _async_compute_register_tile(acc, a0, b0)
        gl.barrier()
        k0 += 32
        if k0 < k:
            async_copy.wait_group(0)
            gl.barrier()
            next_k = k0 + 32
            if next_k < k:
                _async_load_register_tile(
                    a0,
                    b0,
                    a_ptr,
                    b_ptr,
                    pid_m,
                    pid_n,
                    m,
                    n,
                    k,
                    next_k,
                    copy_layout,
                    aligned_row_stride,
                )
                async_copy.commit_group()
            acc = _async_compute_register_tile(acc, a1, b1)
            gl.barrier()
            k0 += 32
    row_grid = gl.expand_dims(rows, 1)
    col_grid = gl.expand_dims(cols, 0)
    gl.store(c_ptr + row_grid * n + col_grid, acc, mask=(row_grid < m) & (col_grid < n))


@gluon.jit(do_not_specialize=['m', 'n', 'k'], do_not_specialize_on_alignment=['m', 'n', 'k'])
def async4_pipeline_kernel(a_ptr, b_ptr, c_ptr, m, n, k):
    _async_register_pipeline_impl(
        a_ptr, b_ptr, c_ptr, m, n, k, _FLAT_2048_LAYOUT, _TILE_64_SHARED, False
    )


@gluon.jit
def _async16_load_per_operand(a_shared, b_shared, a_ptr, b_ptr, pid_m, pid_n, m, n, k, k0):
    """Issue one X4-owned tile pair; select width separately for A and B.

    Each logical pack remains ``p = 4 * tid + q * 512`` whatever the row
    stride.  The unaligned arm is intentionally still an X4 distributed
    tensor: the lowering scalarizes it into four 4-B operations rather than
    reassigning its components to four different threads.
    """
    p = gl.arange(0, 2048, _FLAT_2048_X4_LAYOUT)
    a_row = p // 32
    a_col = p - a_row * 32
    b_row = p // 64
    b_col = p - b_row * 64

    # A rows have pitch K.  K is rounded and annotated only under the exact
    # runtime condition that makes the transformation an identity.  k0 steps
    # by 32, so its annotated form preserves the 16-B pack alignment.
    if (k % 4) == 0:
        k_a = (k // 4) * 4
        k_a = gl.multiple_of(k_a, 4)
        k0_a = gl.multiple_of(k0 + pid_m * 0, 32)
        async_copy.async_copy_global_to_shared(
            a_shared.reshape([2048]),
            a_ptr + (pid_m * 64 + a_row) * k_a + k0_a + a_col,
            mask=((pid_m * 64 + a_row) < m) & ((k0_a + a_col) < k_a),
            cache_modifier=".cg",
        )
    else:
        async_copy.async_copy_global_to_shared(
            a_shared.reshape([2048]),
            a_ptr + (pid_m * 64 + a_row) * k + k0 + a_col,
            mask=((pid_m * 64 + a_row) < m) & ((k0 + a_col) < k),
            cache_modifier=".ca",
        )

    # B rows have pitch N.  Its vectorization proof is independent of K: a
    # K-tail never shifts a B row start, whereas an odd N does.
    if (n % 4) == 0:
        n_b = (n // 4) * 4
        n_b = gl.multiple_of(n_b, 4)
        async_copy.async_copy_global_to_shared(
            b_shared.reshape([2048]),
            b_ptr + (k0 + b_row) * n_b + pid_n * 64 + b_col,
            mask=((k0 + b_row) < k) & ((pid_n * 64 + b_col) < n_b),
            cache_modifier=".cg",
        )
    else:
        async_copy.async_copy_global_to_shared(
            b_shared.reshape([2048]),
            b_ptr + (k0 + b_row) * n + pid_n * 64 + b_col,
            mask=((k0 + b_row) < k) & ((pid_n * 64 + b_col) < n),
            cache_modifier=".ca",
        )


@gluon.jit
def _async16_wait_per_operand_impl(a_ptr, b_ptr, c_ptr, m, n, k):
    """One-buffer async16 policy; computation is shared with every branch."""
    pid_n = gl.program_id(0)
    pid_m = gl.program_id(1)
    rows = pid_m * 64 + gl.arange(0, 64, gl.SliceLayout(1, _TILE_64_LAYOUT))
    cols = pid_n * 64 + gl.arange(0, 64, gl.SliceLayout(0, _TILE_64_LAYOUT))
    a_shared = gl.allocate_shared_memory(gl.float32, [64, 32], _TILE_64_SHARED_X4)
    b_shared = gl.allocate_shared_memory(gl.float32, [32, 64], _TILE_64_SHARED_X4)
    acc = gl.full([64, 64], 0.0, gl.float32, _TILE_64_LAYOUT)

    k0 = 0
    while k0 < k:
        _async16_load_per_operand(a_shared, b_shared, a_ptr, b_ptr, pid_m, pid_n, m, n, k, k0)
        async_copy.commit_group()
        async_copy.wait_group(0)
        gl.barrier()
        acc = _async_compute_register_tile(acc, a_shared, b_shared)
        gl.barrier()
        k0 += 32

    row_grid = gl.expand_dims(rows, 1)
    col_grid = gl.expand_dims(cols, 0)
    gl.store(c_ptr + row_grid * n + col_grid, acc, mask=(row_grid < m) & (col_grid < n))


@gluon.jit
def _async16_pipeline_per_operand_impl(a_ptr, b_ptr, c_ptr, m, n, k):
    """Two-buffer form; the copy policy is shared, not four full kernels."""
    pid_n = gl.program_id(0)
    pid_m = gl.program_id(1)
    rows = pid_m * 64 + gl.arange(0, 64, gl.SliceLayout(1, _TILE_64_LAYOUT))
    cols = pid_n * 64 + gl.arange(0, 64, gl.SliceLayout(0, _TILE_64_LAYOUT))
    a0 = gl.allocate_shared_memory(gl.float32, [64, 32], _TILE_64_SHARED_X4)
    b0 = gl.allocate_shared_memory(gl.float32, [32, 64], _TILE_64_SHARED_X4)
    a1 = gl.allocate_shared_memory(gl.float32, [64, 32], _TILE_64_SHARED_X4)
    b1 = gl.allocate_shared_memory(gl.float32, [32, 64], _TILE_64_SHARED_X4)
    acc = gl.full([64, 64], 0.0, gl.float32, _TILE_64_LAYOUT)

    if k > 0:
        _async16_load_per_operand(a0, b0, a_ptr, b_ptr, pid_m, pid_n, m, n, k, 0)
        async_copy.commit_group()
    k0 = 0
    while k0 < k:
        async_copy.wait_group(0)
        gl.barrier()
        next_k = k0 + 32
        if next_k < k:
            _async16_load_per_operand(a1, b1, a_ptr, b_ptr, pid_m, pid_n, m, n, k, next_k)
            async_copy.commit_group()
        acc = _async_compute_register_tile(acc, a0, b0)
        gl.barrier()
        k0 += 32
        if k0 < k:
            async_copy.wait_group(0)
            gl.barrier()
            next_k = k0 + 32
            if next_k < k:
                _async16_load_per_operand(a0, b0, a_ptr, b_ptr, pid_m, pid_n, m, n, k, next_k)
                async_copy.commit_group()
            acc = _async_compute_register_tile(acc, a1, b1)
            gl.barrier()
            k0 += 32

    row_grid = gl.expand_dims(rows, 1)
    col_grid = gl.expand_dims(cols, 0)
    gl.store(c_ptr + row_grid * n + col_grid, acc, mask=(row_grid < m) & (col_grid < n))


@gluon.jit(do_not_specialize=['m', 'n', 'k'], do_not_specialize_on_alignment=['m', 'n', 'k'])
def async16_pipeline_kernel(a_ptr, b_ptr, c_ptr, m, n, k):
    _async16_pipeline_per_operand_impl(a_ptr, b_ptr, c_ptr, m, n, k)


KERNELS = {
    "direct": direct_kernel,
    "shared": shared_kernel,
    "register": register_kernel,
    "async4_wait": async4_wait_kernel,
    "async16_wait": async16_wait_kernel,
    "async4_pipeline": async4_pipeline_kernel,
    "async16_pipeline": async16_pipeline_kernel,
}
# Triton returns the compiled kernel object from a launch.  Keeping the latest
# object is deliberately side-channel-only: it lets the benchmark harness dump
# PTX/SASS after a real launch without changing the timed call or allocating C.
LAST_COMPILED = {}


def launch(a, b, out, stage: str):
    """Launch ``stage`` into preallocated ``out`` on PyTorch's current stream.

    The interface deliberately accepts the output instead of allocating it: the
    benchmark harness can therefore exclude allocation from the timed region.
    """
    if stage not in KERNELS:
        raise ValueError(f"unknown controlled Gluon GEMM stage: {stage}")
    if a.dtype != torch.float32 or b.dtype != torch.float32 or out.dtype != torch.float32:
        raise TypeError("controlled Gluon GEMM requires FP32 A, B and C")
    if a.ndim != 2 or b.ndim != 2 or out.ndim != 2:
        raise ValueError("controlled Gluon GEMM requires rank-2 tensors")
    if not (a.is_cuda and b.is_cuda and out.is_cuda and a.device == b.device == out.device):
        raise ValueError("A, B and C must be on the same CUDA device")
    m, k = a.shape
    kb, n = b.shape
    if k != kb or tuple(out.shape) != (m, n) or max(m, n, k) >= 2**31:
        raise ValueError("expected Int32-safe A[M,K], B[K,N], preallocated C[M,N]")
    if not (a.is_contiguous() and b.is_contiguous() and out.is_contiguous()):
        raise ValueError("controlled Gluon GEMM requires contiguous row-major tensors")

    tile = 16 if stage in ("direct", "shared") else 64
    warps = 8 if stage in ("direct", "shared") else 4
    LAST_COMPILED[stage] = KERNELS[stage][(triton.cdiv(n, tile), triton.cdiv(m, tile))](
        a, b, out, m, n, k, num_warps=warps
    )
    return out


def last_asm(stage: str):
    """Return Triton's assembly map for the latest real launch of ``stage``."""
    try:
        return LAST_COMPILED[stage].asm
    except KeyError as exc:
        raise RuntimeError(f"launch stage {stage!r} before requesting assembly") from exc
