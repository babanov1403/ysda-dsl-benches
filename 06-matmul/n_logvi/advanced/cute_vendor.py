"""Vendor-derived CuTe DSL Hopper TMA + WGMMA reference.

This automatic-layout reference adapts the bundled, provenance-marked
CUTLASS Hopper implementation to the project's preallocated-output contract.
It uses one 128-thread warpgroup per CTA, a 64x64x64 FP16->FP32 tile, two A/B
TMA stages, WGMMA, and the vendor helper's compatible 128-byte SMEM swizzle.
It is not a lane-matched controlled implementation and contains no fallback.
Only offline SM90a lowering has been checked here; GPU correctness and timing
remain separate work.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cutlass
import torch
from cuda.bindings import driver as cuda
from cutlass import cute
from cutlass.base_dsl.compiler import DumpDir
from cutlass.cute.runtime import from_dlpack

# Support import as ``advanced.cute_gemm`` and direct notebook-file loading.
_N_LOGVI_ROOT = Path(__file__).resolve().parents[1]
if str(_N_LOGVI_ROOT) not in sys.path:
    sys.path.insert(0, str(_N_LOGVI_ROOT))

from vendor.hopper_dense_gemm import HopperWgmmaGemmKernel


@dataclass(frozen=True)
class CuteWgmmaConfig:
    """Fixed common Hopper policy; there is deliberately no autotuner."""

    bm: int = 64
    bn: int = 64
    bk: int = 64
    num_warps: int = 4
    num_stages: int = 2
    group_m: int = 1
    swizzle_bytes: int = 128


COMMON_CONFIG = CuteWgmmaConfig()
LAST_COMPILED: dict[CuteWgmmaConfig, Any] = {}


class _TwoStageHopperGemm(HopperWgmmaGemmKernel):
    """Vendor TMA/WGMMA protocol with an explicit two-stage A/B policy."""

    def __init__(self, config: CuteWgmmaConfig) -> None:
        super().__init__(cutlass.Float32, (config.bm, config.bn), (1, 1))
        self._experiment_config = config

    def _compute_stages(
        self,
        tile_shape_mnk: tuple[int, int, int],
        a_dtype: type[cutlass.Numeric],
        b_dtype: type[cutlass.Numeric],
        smem_capacity: int,
        occupancy: int,
    ) -> tuple[int, int]:
        # This changes only vendor's occupancy heuristic.  Its mbarrier,
        # producer/consumer and WGMMA-group sequencing remains untouched.
        del tile_shape_mnk, a_dtype, b_dtype, smem_capacity, occupancy
        return self._experiment_config.num_stages, 1


def _require_int32(*values: int) -> None:
    if any(value < 0 or value >= (1 << 31) for value in values):
        raise ValueError("M/N/K and leading dimensions must fit signed Int32")


def _validate_matrix(name: str, tensor: torch.Tensor, dtype: torch.dtype) -> None:
    if not tensor.is_cuda or tensor.ndim != 2 or tensor.dtype != dtype:
        raise TypeError(f"{name} must be a rank-2 CUDA {dtype} tensor")
    if tensor.stride(1) != 1 or tensor.stride(0) < tensor.shape[1]:
        raise ValueError(
            f"{name} must be a non-overlapping row-major view with optional row padding"
        )
    if tensor.data_ptr() % 16:
        raise ValueError(f"{name}.data_ptr() must be 16-byte aligned for TMA")
    alignment_elements = 8 if dtype == torch.float16 else 4
    if tensor.stride(0) % alignment_elements:
        raise ValueError(f"{name}.stride(0) must be a multiple of {alignment_elements} elements")
    rows, cols = (int(value) for value in tensor.shape)
    max_offset = 0 if rows == 0 else (rows - 1) * tensor.stride(0) + cols
    _require_int32(rows, cols, tensor.stride(0), tensor.numel(), max_offset)


def _validate_inputs(
    a: torch.Tensor, b: torch.Tensor, out: torch.Tensor
) -> tuple[int, int, int, int, int, int]:
    _validate_matrix("a", a, torch.float16)
    _validate_matrix("b", b, torch.float16)
    _validate_matrix("out", out, torch.float32)
    if not (a.device == b.device == out.device):
        raise ValueError("a, b, and out must be on the same CUDA device")
    if torch._C._overlaps(out, a) or torch._C._overlaps(out, b):
        raise ValueError("out must not overlap a or b")
    m, k = (int(value) for value in a.shape)
    kb, n = (int(value) for value in b.shape)
    if kb != k or tuple(out.shape) != (m, n):
        raise ValueError("expected a=(M,K), b=(K,N), out=(M,N)")
    if m == 0 or n == 0:
        raise ValueError("M and N must be positive because a CUDA grid cannot be empty")
    return m, n, k, int(a.stride(0)), int(b.stride(0)), int(out.stride(0))


def _validate_config(config: CuteWgmmaConfig) -> None:
    if config != COMMON_CONFIG:
        raise ValueError(
            "only the fixed 64x64x64, four-warp, two-stage common Hopper "
            "configuration is implemented"
        )


def _dynamic_vendor_tensors(
    a: torch.Tensor, b: torch.Tensor, out: torch.Tensor
) -> tuple[cute.Tensor, cute.Tensor, cute.Tensor]:
    """Create no-copy vendor views with dynamic logical extents and pitches.

    The vendor math convention is A[M,K,L] times B[N,K,L].  ``b.T`` and the
    added L=1 mode only alter metadata: storage stays conventional row-major
    B[K,N].  ``leading_dim=1`` keeps K/N pitches runtime values rather than
    Python specializations.  Logical descriptor extents drive TMA OOB zero-fill
    for A/B and prevent stores outside logical C.
    """

    m, k = a.shape
    n = b.shape[1]
    av = a.as_strided((m, k, 1), (a.stride(0), 1, m * a.stride(0)))
    bv = b.as_strided((n, k, 1), (1, b.stride(0), k * b.stride(0)))
    cv = out.as_strided((m, n, 1), (out.stride(0), 1, m * out.stride(0)))
    a_vendor = from_dlpack(av, assumed_align=16).mark_layout_dynamic(leading_dim=1)
    b_vendor = from_dlpack(bv, assumed_align=16).mark_layout_dynamic(leading_dim=0)
    out_vendor = from_dlpack(cv, assumed_align=16).mark_layout_dynamic(leading_dim=1)
    return a_vendor, b_vendor, out_vendor


@dataclass
class PreparedRunner:
    """A precompiled launch closure retaining all tensor/descriptor owners."""

    compiled: Any
    a_vendor: cute.Tensor
    b_vendor: cute.Tensor
    out_vendor: cute.Tensor
    references: tuple[torch.Tensor, torch.Tensor, torch.Tensor]
    config: CuteWgmmaConfig
    dimensions: tuple[int, int, int, int, int, int]

    def __call__(self, stream: cuda.CUstream) -> None:
        self.compiled(self.a_vendor, self.b_vendor, self.out_vendor, stream)


def prepare_runner(
    a: torch.Tensor,
    b: torch.Tensor,
    out: torch.Tensor,
    *,
    config: CuteWgmmaConfig = COMMON_CONFIG,
    compile_dir: Path | None = None,
) -> PreparedRunner:
    """Compile and wrap tensor metadata outside timing; return the callable.

    Dynamic CuTe layouts carry M/N/K and lda/ldb/ldc at runtime.  There is no
    descriptor cache, so each returned runner makes its retention/lifetime
    explicit and no shape sweep silently accumulates device allocations.
    The compiled host function still encodes its opaque tensor maps per call;
    use graph replay to isolate GPU kernel time from this host-side work.
    """

    _validate_config(config)
    dimensions = _validate_inputs(a, b, out)
    a_vendor, b_vendor, out_vendor = _dynamic_vendor_tensors(a, b, out)
    target = compile_dir or _N_LOGVI_ROOT / ".artifacts" / "advanced" / "compile" / "cute_vendor"
    target.mkdir(parents=True, exist_ok=True)
    compiled = cute.compile[
        cute.GPUArch("sm_90a"), cute.KeepPTX, cute.KeepCUBIN, DumpDir(str(target))
    ](
        _TwoStageHopperGemm(config),
        a_vendor,
        b_vendor,
        out_vendor,
        cuda.CUstream(0),
    )
    LAST_COMPILED[config] = compiled
    return PreparedRunner(
        compiled=compiled,
        a_vendor=a_vendor,
        b_vendor=b_vendor,
        out_vendor=out_vendor,
        references=(a, b, out),
        config=config,
        dimensions=dimensions,
    )


def launch(
    a: torch.Tensor,
    b: torch.Tensor,
    out: torch.Tensor,
    stream: cuda.CUstream,
    *,
    config: CuteWgmmaConfig = COMMON_CONFIG,
) -> None:
    """One-shot convenience call; benchmarks must use ``prepare_runner``."""

    prepare_runner(a, b, out, config=config)(stream)


def assembly_metadata(compiled: Any) -> dict[str, int | str]:
    """Report direct lowering evidence only; never infer a fallback.

    WGMMA's shared-memory swizzle is encoded in the runtime-built 64-bit
    descriptors, not spelled as ``.swizzle128`` in PTX.  The explicit policy
    value below is therefore intentionally not presented as a PTX string hit.
    """

    ptx = getattr(compiled, "__ptx__", "")
    return {
        "ptx_bytes": len(ptx),
        "tma_bulk_tensor": ptx.count("cp.async.bulk.tensor"),
        "wgmma_async": ptx.count("wgmma.mma_async"),
        "requested_smem_swizzle_bytes": COMMON_CONFIG.swizzle_bytes,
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
