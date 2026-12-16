"""Small, readable CuTe DSL GEMMs used by ``cute_gemm_bench.py``.

The first three kernels deliberately form a learning ladder rather than trying
to compete with cuBLAS:

* ``simt_naive``: one FP32 FMA chain per output, directly from DRAM;
* ``simt_shared``: a 32x32 CTA cooperatively caches 32 K values in SMEM;
* ``simt_register_tiled``: each of 16x16 threads owns a 2x2 FP32 register tile.

They accept contiguous FP32 tensors.  ``tensorcore_fp16`` is a separate,
documented wrapper around PyTorch's cuBLASLt dispatch, included as a numerical
and performance reference, not misrepresented as a hand-written CuTe kernel.

The standalone SIMT ladder below intentionally stays pedagogical.  The
companion ``vendor/hopper_dense_gemm.py`` is the explicit, provenance-marked
NVIDIA CUTLASS v4.8.1 TMA+WGMMA reference: it owns TMA barriers, cluster setup,
and warpgroup synchronization and has separately saved PTX evidence.
"""

from __future__ import annotations

import sys
from pathlib import Path

# The file is runnable directly from its personal subdirectory as well as from
# a notebook launched at the repository root.
_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

import cutlass
import cutlass.cute as cute
import torch
import cuda.bindings.driver as cuda


@cute.kernel
def _naive_kernel(a: cute.Tensor, b: cute.Tensor, c: cute.Tensor):
    """One thread computes one C[m,n]; this is the SIMT baseline."""
    tx, _, _ = cute.arch.thread_idx()
    bx, by, _ = cute.arch.block_idx()
    m = by * 16 + tx // 16
    n = bx * 16 + tx % 16
    if m < c.shape[0] and n < c.shape[1]:
        acc = cutlass.Float32(0.0)
        for k in cutlass.range(cutlass.Int32(0), a.shape[1], cutlass.Int32(1)):
            acc = acc + a[m, k] * b[k, n]
        c[m, n] = acc


@cute.jit
def simt_naive(
    a: cute.Tensor, b: cute.Tensor, c: cute.Tensor,
    stream: cuda.CUstream = cuda.CUstream(cuda.CUstream_flags.CU_STREAM_DEFAULT),
):
    """FP32 SIMT reference.  A/B/C are row-major matrices (M,K),(K,N),(M,N)."""
    _naive_kernel(a, b, c).launch(
        grid=((c.shape[1] + 15) // 16, (c.shape[0] + 15) // 16, 1),
        block=(256, 1, 1),
        stream=stream,
    )


@cute.kernel
def _shared_kernel(a: cute.Tensor, b: cute.Tensor, c: cute.Tensor):
    """32x32x32 blocked SIMT GEMM with explicit cooperative SMEM staging."""
    tid, _, _ = cute.arch.thread_idx()
    bx, by, _ = cute.arch.block_idx()
    row = tid // 32
    col = tid % 32
    m = by * 32 + row
    n = bx * 32 + col
    # Linear storage is intentional: it makes the cooperative mapping obvious.
    # B has one padding column so the row-wise read avoids a pathological bank
    # conflict pattern on older architectures too.
    smem_a = cutlass.Array(cutlass.Float32, (32 * 32,), space=cutlass.AddressSpace.smem)
    smem_b = cutlass.Array(cutlass.Float32, (32 * 33,), space=cutlass.AddressSpace.smem)
    acc = cutlass.Float32(0.0)
    for k0 in cutlass.range(cutlass.Int32(0), a.shape[1], cutlass.Int32(32)):
        ka = k0 + col
        kb = k0 + row
        smem_a[row * 32 + col] = a[m, ka] if (m < a.shape[0] and ka < a.shape[1]) else 0.0
        smem_b[row * 33 + col] = b[kb, n] if (kb < b.shape[0] and n < b.shape[1]) else 0.0
        cute.arch.sync_threads()
        for kk in cutlass.range_constexpr(32):
            acc = acc + smem_a[row * 32 + kk] * smem_b[kk * 33 + col]
        cute.arch.sync_threads()
    if m < c.shape[0] and n < c.shape[1]:
        c[m, n] = acc


@cute.jit
def simt_shared(
    a: cute.Tensor, b: cute.Tensor, c: cute.Tensor,
    stream: cuda.CUstream = cuda.CUstream(cuda.CUstream_flags.CU_STREAM_DEFAULT),
):
    """FP32 SIMT GEMM with a 32x32x32 shared-memory tile."""
    _shared_kernel(a, b, c).launch(
        grid=((c.shape[1] + 31) // 32, (c.shape[0] + 31) // 32, 1),
        block=(1024, 1, 1),
        stream=stream,
    )


@cute.kernel
def _register_tiled_kernel(a: cute.Tensor, b: cute.Tensor, c: cute.Tensor):
    """32x32 output CTA: each of 256 threads retains a 2x2 FP32 tile."""
    tid, _, _ = cute.arch.thread_idx()
    bx, by, _ = cute.arch.block_idx()
    row = tid // 16
    col = tid % 16
    m0 = by * 32 + row * 2
    n0 = bx * 32 + col * 2
    a00 = cutlass.Float32(0.0); a01 = cutlass.Float32(0.0)
    a10 = cutlass.Float32(0.0); a11 = cutlass.Float32(0.0)
    # Register tiling reduces the number of C accumulators' store paths and
    # exposes four independent FMAs for the compiler scheduler.
    for k in cutlass.range(cutlass.Int32(0), a.shape[1], cutlass.Int32(1)):
        x0 = a[m0, k] if m0 < a.shape[0] else 0.0
        x1 = a[m0 + 1, k] if m0 + 1 < a.shape[0] else 0.0
        y0 = b[k, n0] if n0 < b.shape[1] else 0.0
        y1 = b[k, n0 + 1] if n0 + 1 < b.shape[1] else 0.0
        a00 = a00 + x0 * y0; a01 = a01 + x0 * y1
        a10 = a10 + x1 * y0; a11 = a11 + x1 * y1
    if m0 < c.shape[0] and n0 < c.shape[1]: c[m0, n0] = a00
    if m0 < c.shape[0] and n0 + 1 < c.shape[1]: c[m0, n0 + 1] = a01
    if m0 + 1 < c.shape[0] and n0 < c.shape[1]: c[m0 + 1, n0] = a10
    if m0 + 1 < c.shape[0] and n0 + 1 < c.shape[1]: c[m0 + 1, n0 + 1] = a11


@cute.jit
def simt_register_tiled(
    a: cute.Tensor, b: cute.Tensor, c: cute.Tensor,
    stream: cuda.CUstream = cuda.CUstream(cuda.CUstream_flags.CU_STREAM_DEFAULT),
):
    """FP32 register-tiled SIMT GEMM; 2x2 FP32 accumulators per thread."""
    _register_tiled_kernel(a, b, c).launch(
        grid=((c.shape[1] + 31) // 32, (c.shape[0] + 31) // 32, 1),
        block=(256, 1, 1),
        stream=stream,
    )


def tensorcore_fp16(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Reference dispatch: FP16 inputs, FP32 accumulation mode requested by PyTorch.

    This calls the vendor library and is deliberately *not* included in the
    CuTe-kernel assembly dump.  It provides an honest Tensor Core baseline.
    """
    return torch.mm(a, b)


VARIANTS = {
    "simt_naive": simt_naive,
    "simt_shared": simt_shared,
    "simt_register_tiled": simt_register_tiled,
}
