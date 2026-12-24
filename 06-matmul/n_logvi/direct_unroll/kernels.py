"""Three front ends for one direct FP32 GEMM unroll experiment.

Each implementation has the same logical contract: a 16x16, 256-thread CTA
computes one scalar C value per thread directly from global memory.  ``U`` is
the requested compile-time K-loop unroll factor.  Runtime M/N/K stay dynamic.
"""

from __future__ import annotations

import json
import sys
from functools import lru_cache
from pathlib import Path

import cuda.bindings.driver as cuda
import cutlass
import torch
from cutlass import cute
from triton.experimental import gluon
from triton.experimental.gluon import language as gl

HERE = Path(__file__).resolve().parent
NLOGVI = HERE.parent
ROOT = NLOGVI.parents[1]
for path in (ROOT, NLOGVI):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from controlled.assembly import dump_cute, dump_triton, ptx_entry, sass_entry, static_features

UNROLLS = (1, 4, 16)
TILE_M = TILE_N = THREADS_X = THREADS_Y = 16


def _validate(
    a: torch.Tensor, b: torch.Tensor, out: torch.Tensor, unroll: int
) -> tuple[int, int, int]:
    if unroll not in UNROLLS:
        raise ValueError(f'unroll must be one of {UNROLLS}, got {unroll}')
    if not (a.is_cuda and b.is_cuda and out.is_cuda and a.device == b.device == out.device):
        raise ValueError('A, B and C must be CUDA tensors on one device')
    if any(t.dtype != torch.float32 or t.ndim != 2 or not t.is_contiguous() for t in (a, b, out)):
        raise ValueError('A, B and C must be contiguous rank-2 float32 tensors')
    m, k = map(int, a.shape)
    kb, n = map(int, b.shape)
    if (
        k != kb
        or tuple(out.shape) != (m, n)
        or max(m, n, k, a.numel(), b.numel(), out.numel()) >= 2**31
    ):
        raise ValueError('expected Int32-safe A[M,K], B[K,N], preallocated C[M,N]')
    tensors = (a, b, out)
    if any(t.data_ptr() % 16 for t in tensors):
        raise ValueError('A, B and C must be 16-byte aligned for the CuTe ABI')

    def byte_range(tensor: torch.Tensor) -> tuple[int, int]:
        begin = tensor.data_ptr()
        return begin, begin + tensor.numel() * tensor.element_size()

    out_begin, out_end = byte_range(out)
    for name, tensor in (('A', a), ('B', b)):
        begin, end = byte_range(tensor)
        if max(out_begin, begin) < min(out_end, end):
            raise ValueError(f'C must not overlap {name} storage')
    return m, n, k


@lru_cache(maxsize=1)
def _cuda_module():
    from torch.utils.cpp_extension import load

    return load(
        name='nlogvi_direct_unroll_control',
        sources=[str(HERE / 'cuda.cu')],
        extra_cuda_cflags=[
            '-O3',
            '--fmad=true',
            '-lineinfo',
            '-gencode=arch=compute_90a,code=[sm_90a,compute_90a]',
        ],
        verbose=True,
    )


@lru_cache(maxsize=3)
def _cute_launch(unroll: int):
    @cute.kernel
    def kernel(
        a: cute.Tensor,
        b: cute.Tensor,
        c: cute.Tensor,
        m: cutlass.Int32,
        n: cutlass.Int32,
        k: cutlass.Int32,
    ):
        tx, ty, _ = cute.arch.thread_idx()
        bx, by, _ = cute.arch.block_idx()
        row = by * TILE_M + ty
        col = bx * TILE_N + tx
        if row < m and col < n:
            acc = cutlass.Float32(0.0)
            kk = cutlass.Int32(0)
            # The closure value is a Python compile-time literal. ``range_constexpr``
            # asks CuTe to emit U scalar FMA operations in the main loop body.
            while kk + unroll <= k:
                for q in cutlass.range_constexpr(unroll):
                    acc = cute.math.fma(a[row * k + kk + q], b[(kk + q) * n + col], acc)
                kk += unroll
            while kk < k:
                acc = cute.math.fma(a[row * k + kk], b[kk * n + col], acc)
                kk += 1
            c[row * n + col] = acc

    @cute.jit
    def launch(
        a: cute.Tensor,
        b: cute.Tensor,
        c: cute.Tensor,
        m: cutlass.Int32,
        n: cutlass.Int32,
        k: cutlass.Int32,
        stream: cuda.CUstream,
    ):
        kernel(a, b, c, m, n, k).launch(
            grid=(cute.ceil_div(n, TILE_N), cute.ceil_div(m, TILE_M), 1),
            block=(THREADS_X, THREADS_Y, 1),
            stream=stream,
        )

    return launch


@lru_cache(maxsize=3)
def _gluon_kernel(unroll: int):
    layout = gl.BlockedLayout(
        size_per_thread=[1], threads_per_warp=[32], warps_per_cta=[8], order=[0]
    )

    @gluon.jit(do_not_specialize=['m', 'n', 'k'], do_not_specialize_on_alignment=['m', 'n', 'k'])
    def kernel(a, b, c, m, n, k, u: gl.constexpr, tm: gl.constexpr, tn: gl.constexpr):
        p = gl.arange(0, tm * tn, layout)
        rows = gl.program_id(1) * tm + p // tn
        cols = gl.program_id(0) * tn + p - (p // tn) * tn
        valid = (rows < m) & (cols < n)
        acc = gl.full([256], 0.0, gl.float32, layout)
        kk = 0
        while kk + u <= k:
            # ``static_range`` is essential: a normal ``range`` would make q
            # a dynamic loop variable and no longer request this source-level
            # unroll control.
            for q in gl.static_range(0, u):
                av = gl.load(a + rows * k + kk + q, mask=valid, other=0.0)
                bv = gl.load(b + (kk + q) * n + cols, mask=valid, other=0.0)
                acc = gl.fma(av, bv, acc)
            kk += u
        while kk < k:
            av = gl.load(a + rows * k + kk, mask=valid, other=0.0)
            bv = gl.load(b + kk * n + cols, mask=valid, other=0.0)
            acc = gl.fma(av, bv, acc)
            kk += 1
        gl.store(c + rows * n + cols, acc, mask=valid)

    return kernel


class Bound:
    """One real compiled kernel, plus exact assembly capture after launch."""

    def __init__(
        self,
        backend: str,
        unroll: int,
        a: torch.Tensor,
        b: torch.Tensor,
        out: torch.Tensor,
        artifact_dir,
    ):
        if backend not in ('cuda', 'cute', 'gluon'):
            raise ValueError(f'unknown backend {backend!r}')
        self.backend, self.unroll, self.a, self.b, self.out = backend, unroll, a, b, out
        self.m, self.n, self.k = _validate(a, b, out, unroll)
        self.name = f'{backend}_u{unroll}'
        self.artifact_dir = Path(artifact_dir)
        self.compiled = None
        if backend == 'cuda':
            self.module = _cuda_module()
        elif backend == 'cute':
            from cutlass.base_dsl.compiler import DumpDir
            from cutlass.cute.runtime import from_dlpack

            self.wrapped = [
                from_dlpack(t.view(-1), assumed_align=16).mark_layout_dynamic(leading_dim=0)
                for t in (a, b, out)
            ]
            self.launch = _cute_launch(unroll)
            target = self.artifact_dir / 'compile'
            target.mkdir(parents=True, exist_ok=True)
            stream = cuda.CUstream(torch.cuda.current_stream(a.device).cuda_stream)
            # Keep PTX/CUBIN from the actual JIT object.  Shape metadata is
            # dynamic, so M/N/K do not become specialisation constants.
            self.compiled = cute.compile[
                cute.KeepPTX, cute.KeepCUBIN, cute.GenerateLineInfo(True), DumpDir(str(target))
            ](self.launch, *self.wrapped, self.m, self.n, self.k, stream)
        else:
            self.kernel = _gluon_kernel(unroll)

    def __call__(self):
        if self.backend == 'cuda':
            self.module.launch(self.a, self.b, self.out, self.unroll)
        elif self.backend == 'cute':
            stream = cuda.CUstream(torch.cuda.current_stream(self.a.device).cuda_stream)
            self.compiled(*self.wrapped, self.m, self.n, self.k, stream)
        else:
            import triton

            self.compiled = self.kernel[(triton.cdiv(self.n, TILE_N), triton.cdiv(self.m, TILE_M))](
                self.a,
                self.b,
                self.out,
                self.m,
                self.n,
                self.k,
                self.unroll,
                TILE_M,
                TILE_N,
                num_warps=8,
            )
        return self.out

    def assembly(self):
        """Dump the exact object that was launched, never a source-derived surrogate."""
        self.artifact_dir.mkdir(parents=True, exist_ok=True)
        if self.backend == 'cuda':
            from common.asm import so_asm

            complete = so_asm(self.module.__file__)
            (self.artifact_dir / 'module.ptx').write_text(complete['ptx'])
            (self.artifact_dir / 'module.sass').write_text(complete['sass'])
            symbol_fragment = f'direct_unrollILi{self.unroll}E'
            try:
                entry, ptx = ptx_entry(complete['ptx'], symbol_fragment)
                (self.artifact_dir / 'kernel.ptx').write_text(ptx)
                (self.artifact_dir / 'kernel.sass').write_text(sass_entry(complete['sass'], entry))
                selected = True
            except ValueError as exc:  # preserve complete exact module for review
                entry, ptx, selected = None, complete['ptx'], False
                (self.artifact_dir / 'kernel.ptx').write_text(ptx)
                (self.artifact_dir / 'selection_error.txt').write_text(
                    f'{type(exc).__name__}: {exc}\n'
                )
            result = {
                **dict(self.module.resources(self.unroll)),
                'entry': entry,
                'selected_entry': selected,
                'features': static_features(ptx),
            }
        elif self.backend == 'cute':
            if self.compiled is None:
                raise RuntimeError('launch before assembly dump')
            result = dump_cute(self.compiled, self.artifact_dir)
        else:
            if self.compiled is None:
                raise RuntimeError('launch before assembly dump')
            result = dump_triton(self.compiled, self.artifact_dir)
        result.update(
            {
                'requested_unroll': self.unroll,
                'mapping': '16x16 CTA; 256 threads; one FP32 C/thread; direct global loads',
                # This remains unknown until PTX/SASS is manually reviewed;
                # source syntax or a static opcode count alone is not proof.
                'requested_unroll_honored': None,
            }
        )
        (self.artifact_dir / 'resources.json').write_text(json.dumps(result, indent=2) + '\n')
        return result
