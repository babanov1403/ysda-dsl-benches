"""Locally-authored Hopper CuTe DSL GEMM: TMA loads + WGMMA + scalar C store.

The kernel deliberately has one 128-thread CTA (one warpgroup), a 64x64x64
tile and exactly two A/B shared-memory stages.  A and B are conventional
row-major FP16 matrices; C is a preallocated row-major FP32 matrix.  Dynamic
CuTe tensor layouts retain runtime M/N/K and the three leading dimensions.
Its compiled host function still encodes TMA maps per call; graph replay is
used to separate kernel time from that host-side descriptor work.

This is not a wrapper around the CUTLASS dense-GEMM example: the producer,
consumer, two-stage reuse protocol, WGMMA loop, and direct masked scalar
epilogue below are local code.  The small ``hopper_helpers`` calls only build
the architecture-defined 128-B-swizzled SMEM layout and WGMMA atom.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cutlass
import cutlass.utils.hopper_helpers as sm90
import torch
from cuda.bindings import driver as cuda
from cutlass import cute, utils
from cutlass.base_dsl.compiler import DumpDir
from cutlass.cute.runtime import from_dlpack

_BM = _BN = _BK = 64
_STAGES = 2
_THREADS = 128
_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))


@dataclass(frozen=True)
class CuteWgmmaConfig:
    bm: int = _BM
    bn: int = _BN
    bk: int = _BK
    num_warps: int = 4
    num_stages: int = _STAGES
    group_m: int = 1
    swizzle_bytes: int = 128


COMMON_CONFIG = CuteWgmmaConfig()
LAST_COMPILED: dict[CuteWgmmaConfig, Any] = {}


def _require_i32(*xs: int) -> None:
    if any(x < 0 or x >= 2**31 for x in xs):
        raise ValueError("matrix extents and pitches must fit signed Int32")


def _check_matrix(name: str, x: torch.Tensor, dtype: torch.dtype) -> None:
    if not x.is_cuda or x.ndim != 2 or x.dtype != dtype:
        raise TypeError(f"{name} must be a rank-2 CUDA {dtype} tensor")
    if x.stride(1) != 1 or x.stride(0) < x.shape[1]:
        raise ValueError(f"{name} must be a non-overlapping row-major view")
    if x.data_ptr() % 16:
        raise ValueError(f"{name}.data_ptr() must be 16-byte aligned for TMA")
    align = 8 if dtype == torch.float16 else 4
    if x.stride(0) % align:
        raise ValueError(f"{name}.stride(0) must satisfy TMA alignment")
    rows, cols, ld = int(x.shape[0]), int(x.shape[1]), int(x.stride(0))
    _require_i32(rows, cols, ld, rows * ld, 0 if rows == 0 else (rows - 1) * ld + cols)


def _validate(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor) -> tuple[int, ...]:
    _check_matrix("a", a, torch.float16)
    _check_matrix("b", b, torch.float16)
    _check_matrix("out", c, torch.float32)
    if not (a.device == b.device == c.device):
        raise ValueError("a, b, and out must reside on the same CUDA device")
    if torch._C._overlaps(c, a) or torch._C._overlaps(c, b):
        raise ValueError("out must not alias a or b")
    m, k = map(int, a.shape)
    kb, n = map(int, b.shape)
    if kb != k or tuple(c.shape) != (m, n):
        raise ValueError("expected a=(M,K), b=(K,N), out=(M,N)")
    if m == 0 or n == 0:
        raise ValueError("M and N must be positive for a nonempty CUDA grid")
    return m, n, k, int(a.stride(0)), int(b.stride(0)), int(c.stride(0))


def _dynamic_views(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor):
    # B.T is metadata only: physical B[K,N] becomes logical (N,K), with
    # contiguous N, matching WGMMA's MN-major operand. Keep rank two so the
    # TMA instruction has the same dimensionality as CUDA and Gluon.
    return (
        from_dlpack(a, assumed_align=16, use_32bit_stride=True).mark_layout_dynamic(leading_dim=1),
        from_dlpack(b.t(), assumed_align=16, use_32bit_stride=True).mark_layout_dynamic(
            leading_dim=0
        ),
        from_dlpack(c, assumed_align=16, use_32bit_stride=True).mark_layout_dynamic(leading_dim=1),
    )


class _TwoStageKernel:
    """Fixed-policy, locally authored single-warpgroup Hopper kernel."""

    @cute.jit
    def __call__(self, a: cute.Tensor, b_nk: cute.Tensor, c: cute.Tensor, stream: cuda.CUstream):
        # Both helper layouts are the Hopper 128-byte-swizzle layouts (for a
        # 64 element FP16 major dimension, swizzle_bits=3 => 128 bytes).
        tiled_mma = sm90.make_trivial_tiled_mma(
            cutlass.Float16,
            cutlass.Float16,
            utils.LayoutEnum.ROW_MAJOR.sm90_mma_major_mode(),
            utils.LayoutEnum.COL_MAJOR.sm90_mma_major_mode(),
            cutlass.Float32,
            (1, 1, 1),
            tiler_mn=(_BM, _BN),
        )
        a_layout = sm90.make_smem_layout_a(
            utils.LayoutEnum.ROW_MAJOR, (_BM, _BN, _BK), cutlass.Float16, _STAGES
        )
        b_layout = sm90.make_smem_layout_b(
            utils.LayoutEnum.COL_MAJOR, (_BM, _BN, _BK), cutlass.Float16, _STAGES
        )
        a_one = cute.slice_(a_layout, (None, None, 0))
        b_one = cute.slice_(b_layout, (None, None, 0))
        tma_a, a_desc = cute.nvgpu.cpasync.make_tiled_tma_atom(
            cute.nvgpu.cpasync.CopyBulkTensorTileG2SOp(), a, a_one, (_BM, _BK)
        )
        tma_b, b_desc = cute.nvgpu.cpasync.make_tiled_tma_atom(
            cute.nvgpu.cpasync.CopyBulkTensorTileG2SOp(), b_nk, b_one, (_BN, _BK)
        )

        @cute.struct
        class Shared:
            # Keep the two 16-KiB stage arrays contiguous: 32,768 B, then
            # two 64-bit transaction mbarriers (32,784 B total).
            a_smem: cute.struct.Align[
                cute.struct.MemRange[cutlass.Float16, cute.cosize(a_layout)], 128
            ]
            b_smem: cute.struct.Align[
                cute.struct.MemRange[cutlass.Float16, cute.cosize(b_layout)], 128
            ]
            barriers: cute.struct.MemRange[cutlass.Int64, _STAGES]

        self.shared = Shared
        self.kernel(tma_a, a_desc, tma_b, b_desc, c, tiled_mma, a_layout, b_layout).launch(
            grid=(cute.ceil_div(c.shape[1], _BN), cute.ceil_div(c.shape[0], _BM), 1),
            block=(_THREADS, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        tma_a: cute.CopyAtom,
        a: cute.Tensor,
        tma_b: cute.CopyAtom,
        b_nk: cute.Tensor,
        c: cute.Tensor,
        tiled_mma: cute.TiledMma,
        a_layout: cute.ComposedLayout,
        b_layout: cute.ComposedLayout,
    ):
        tid, _, _ = cute.arch.thread_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        bx, by, _ = cute.arch.block_idx()
        smem = cutlass.utils.SmemAllocator().allocate(self.shared)
        s_a = smem.a_smem.get_tensor(a_layout.outer, swizzle=a_layout.inner)
        s_b = smem.b_smem.get_tensor(b_layout.outer, swizzle=b_layout.inner)

        # A is (M,K), B descriptor is (N,K), C is (M,N).  A/B TMA partitions
        # each issue exactly one complete 64x64 tile into the selected stage.
        g_a = cute.local_tile(a, (_BM, _BK), (by, None))
        g_b = cute.local_tile(b_nk, (_BN, _BK), (bx, None))
        g_c = cute.local_tile(c, (_BM, _BN), (by, bx))
        t_as, t_ag = cute.nvgpu.cpasync.tma_partition(
            tma_a, 0, cute.make_layout(1), cute.group_modes(s_a, 0, 2), cute.group_modes(g_a, 0, 2)
        )
        t_bs, t_bg = cute.nvgpu.cpasync.tma_partition(
            tma_b, 0, cute.make_layout(1), cute.group_modes(s_b, 0, 2), cute.group_modes(g_b, 0, 2)
        )

        thr = tiled_mma.get_slice(tid)
        cs_a, cs_b, cg_c = thr.partition_A(s_a), thr.partition_B(s_b), thr.partition_C(g_c)
        cr_a, cr_b = tiled_mma.make_fragment_A(cs_a), tiled_mma.make_fragment_B(cs_b)
        acc = cute.make_rmem_tensor(cg_c.shape, cutlass.Float32)
        acc.fill(cutlass.Float32(0.0))
        cc = thr.partition_C(cute.make_identity_tensor((_BM, _BN)))
        k_tiles = cute.size(g_a, mode=[2])
        bytes_per_stage = cute.size_in_bytes(
            cutlass.Float16, cute.slice_(a_layout, (None, None, 0))
        ) + cute.size_in_bytes(cutlass.Float16, cute.slice_(b_layout, (None, None, 0)))
        barriers = smem.barriers.data_ptr()
        # Exactly two 64-bit barriers, initialized by exactly one lane in
        # warp 0 (an unguarded elect_one would elect once per warp).
        if warp == 0:
            with cute.arch.elect_one():
                cute.arch.mbarrier_init(barriers, 1)
                cute.arch.mbarrier_init(barriers + 1, 1)
        # TMA accesses the local mbarrier through the generic proxy. There
        # are no remote CTAs here; CTA synchronization publishes the init.
        cute.arch.sync_threads()

        # Prime only stage 0.  ``cute.copy`` elects its own issuer, so guard
        # it with warp 0 rather than a single lane; the expectation is issued
        # by exactly one elected lane and covers both whole 64x64 TMA loads.
        if k_tiles > 0 and warp == 0:
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive_and_expect_tx(barriers, bytes_per_stage)
            cute.copy(tma_a, t_ag[(None, 0)], t_as[(None, 0)], tma_bar_ptr=barriers)
            cute.copy(tma_b, t_bg[(None, 0)], t_bs[(None, 0)], tma_bar_ptr=barriers)

        # Match the raw CUDA/Gluon convention: explicitly zero the FP32
        # registers, then accumulate from the first instruction onward.
        tiled_mma.set(cute.nvgpu.warpgroup.Field.ACCUMULATE, True)
        for kt in cutlass.range(k_tiles, unroll=1):
            current = kt % _STAGES
            phase = (kt // _STAGES) % 2
            current_barrier = barriers + current
            # Current stage's TMA has completed for this exact parity.
            cute.arch.mbarrier_wait(current_barrier, phase)
            # At the next iteration this CTA barrier proves every consumer
            # has finished the alternate stage before it is recycled.
            cute.arch.sync_threads()
            next_tile = kt + 1
            next_stage = 1 - current
            if next_tile < k_tiles and warp == 0:
                next_barrier = barriers + next_stage
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive_and_expect_tx(next_barrier, bytes_per_stage)
                cute.copy(
                    tma_a,
                    t_ag[(None, next_tile)],
                    t_as[(None, next_stage)],
                    tma_bar_ptr=next_barrier,
                )
                cute.copy(
                    tma_b,
                    t_bg[(None, next_tile)],
                    t_bs[(None, next_stage)],
                    tma_bar_ptr=next_barrier,
                )
            cute.nvgpu.warpgroup.fence()
            # Four m64n64k16 WGMMA operations consume this 64-wide K tile.
            for kb in cutlass.range_constexpr(4):
                cute.gemm(
                    tiled_mma,
                    acc,
                    cr_a[(None, None, kb, current)],
                    cr_b[(None, None, kb, current)],
                    acc,
                )
                tiled_mma.set(cute.nvgpu.warpgroup.Field.ACCUMULATE, True)
            cute.nvgpu.warpgroup.commit_group()
            cute.nvgpu.warpgroup.wait_group(0)

        # Direct per-ISA-owner scalar store; identity coordinates predicate M/N tails.
        for i in cutlass.range_constexpr(cute.size(acc)):
            coord = cc[i]
            if coord[0] + by * _BM < c.shape[0] and coord[1] + bx * _BN < c.shape[1]:
                cg_c[i] = acc[i]


@dataclass
class PreparedRunner:
    compiled: Any
    a: cute.Tensor
    b: cute.Tensor
    c: cute.Tensor
    references: tuple[torch.Tensor, torch.Tensor, torch.Tensor]
    config: CuteWgmmaConfig
    dimensions: tuple[int, ...]

    def __call__(self, stream: cuda.CUstream) -> None:
        self.compiled(self.a, self.b, self.c, stream)


def prepare_runner(
    a: torch.Tensor,
    b: torch.Tensor,
    out: torch.Tensor,
    *,
    config: CuteWgmmaConfig = COMMON_CONFIG,
    compile_dir: Path | None = None,
) -> PreparedRunner:
    if config != COMMON_CONFIG:
        raise ValueError("only fixed 64x64x64, 128-thread, two-stage Hopper policy is supported")
    dims = _validate(a, b, out)
    av, bv, cv = _dynamic_views(a, b, out)
    # KeepPTX/KeepCUBIN otherwise dump into the caller's current directory.
    target = compile_dir or _ROOT / ".artifacts" / "advanced" / "compile" / "cute"
    target.mkdir(parents=True, exist_ok=True)
    compiled = cute.compile[
        cute.GPUArch("sm_90a"), cute.KeepPTX, cute.KeepCUBIN, DumpDir(str(target))
    ](_TwoStageKernel(), av, bv, cv, cuda.CUstream(0))
    LAST_COMPILED[config] = compiled
    return PreparedRunner(compiled, av, bv, cv, (a, b, out), config, dims)


def launch(
    a: torch.Tensor,
    b: torch.Tensor,
    out: torch.Tensor,
    stream: cuda.CUstream,
    *,
    config: CuteWgmmaConfig = COMMON_CONFIG,
) -> None:
    prepare_runner(a, b, out, config=config)(stream)


def assembly_metadata(compiled: Any) -> dict[str, int | str]:
    ptx = getattr(compiled, "__ptx__", "")
    return {
        "ptx_bytes": len(ptx),
        "tma_bulk_tensor": ptx.count("cp.async.bulk.tensor"),
        "wgmma_async": ptx.count("wgmma.mma_async"),
        "requested_smem_swizzle_bytes": 128,
        "swizzle_ptx_text": "descriptor-encoded (not a PTX mnemonic)",
    }


__all__ = [
    "COMMON_CONFIG",
    "LAST_COMPILED",
    "CuteWgmmaConfig",
    "PreparedRunner",
    "assembly_metadata",
    "launch",
    "prepare_runner",
]
