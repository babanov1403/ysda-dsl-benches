"""Explicit Hopper TMA + WGMMA GEMM experiment written in Triton Gluon.

This is deliberately an *advanced*, architecture-specific path, separate from
the SIMT and MMA.sync controlled baselines.  Its fixed contract is:

* FP16 row-major A[M, K] and B[K, N], FP32 caller-preallocated C[M, N];
* logical M/N/K and physical LDA/LDB/LDC are runtime i32 values;
* 64x64x64 CTA tile, 128 threads (one four-warp warpgroup), two shared stages;
* TMA zero padding for M/N/K tails and masked C stores;
* Hopper's 128-B NVMMA shared layout and explicit asynchronous WGMMA waits.

No fallback is hidden in this module.  If Gluon's Hopper lowering rejects this
combination, ``compile_offline`` records and re-raises that exact failure; it
does not silently replace it with ``gl.dot`` or scalar code.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import triton
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.nvidia import hopper
from triton.experimental.gluon.nvidia.hopper import TensorDescriptor

BM = 64
BN = 64
BK = 64
NUM_WARPS = 4
NUM_STAGES = 2
GROUP_M = 1

# WGMMA consumes shared-memory descriptors.  The 128-B swizzle is requested
# for both operands and is part of the tensor-descriptor ABI on the host.
_A_SHARED = gl.NVMMASharedLayout(
    swizzle_byte_width=128,
    element_bitwidth=16,
    rank=2,
    transposed=False,
)
_B_SHARED = gl.NVMMASharedLayout(
    swizzle_byte_width=128,
    element_bitwidth=16,
    rank=2,
    transposed=False,
)

# Version 3 is the Hopper MMA layout family.  WGMMA v3 distributes its
# 16-row instruction units across the M dimension: four warps cover 4 * 16 =
# 64 rows, while one 64-column instruction covers N.  This is still one
# contiguous four-warp warpgroup / CTA; ``[1, 4]`` would instead request an
# invalid 256-row instruction when coupled with this 64x64 accumulator.
_WGMMA = gl.NVMMADistributedLayout(
    version=[3, 0],
    warps_per_cta=[4, 1],
    instr_shape=[16, 64, 16],
)


@dataclass(frozen=True)
class HopperGemmConfig:
    """Fixed H100 policy, kept explicit to make the experiment auditable."""

    bm: int = BM
    bn: int = BN
    bk: int = BK
    num_warps: int = NUM_WARPS
    num_stages: int = NUM_STAGES
    group_m: int = GROUP_M


COMMON_CONFIG = HopperGemmConfig()
LAST_COMPILED: Any | None = None
OBSERVED_FAILURE: dict[str, str] | None = None


@gluon.jit
def _schedule_cta(pid, m, n, bm: gl.constexpr, bn: gl.constexpr, group_m: gl.constexpr):
    """The same GROUP_M CTA order used by the advanced Triton experiment."""
    tiles_m = gl.cdiv(m, bm)
    tiles_n = gl.cdiv(n, bn)
    group_width = group_m * tiles_n
    group_id = pid // group_width
    first_m = group_id * group_m
    group_size = gl.minimum(tiles_m - first_m, group_m)
    pid_m = first_m + (pid % group_width) % group_size
    pid_n = (pid % group_width) // group_size
    return pid_m, pid_n


@gluon.jit
def _tma_load_stage(
    a_desc,
    b_desc,
    stage_a,
    stage_b,
    barrier,
    pid_m,
    pid_n,
    k_tile,
    bm: gl.constexpr,
    bn: gl.constexpr,
    bk: gl.constexpr,
):
    """Start one zero-padded A/B TMA stage; do not wait here."""
    # ``expect`` supplies the precise bytes to the barrier.  TMA descriptors
    # carry padding_option="zero", so a tail request zero-fills without a
    # software staging store.
    hopper.mbarrier.expect(barrier, bytes_per_cta=2 * (bm * bk + bk * bn))
    hopper.tma.async_load(a_desc, [pid_m * bm, k_tile * bk], barrier, stage_a)
    hopper.tma.async_load(b_desc, [k_tile * bk, pid_n * bn], barrier, stage_b)


@gluon.jit
def _wgmma_stage(acc, stage_a, stage_b, bk: gl.constexpr):
    """Issue K=16 WGMMA operations for one already-ready BK stage."""
    # The descriptor views are advanced by logical K slices.  The exact
    # descriptor arithmetic stays in Gluon's lowering instead of being guessed
    # with raw bitfield shifts here.
    # ``static_range`` is required because a shared-memory descriptor slice
    # takes a compile-time Python integer, not a traced scalar loop induction
    # variable.
    for k_subtile in gl.static_range(0, bk // 16):
        a_k = stage_a.slice(k_subtile * 16, 16, 1)
        b_k = stage_b.slice(k_subtile * 16, 16, 0)
        acc = hopper.warpgroup_mma(a_k, b_k, acc, is_async=True)
    return acc


@gluon.jit(
    do_not_specialize=["m", "n", "k", "lda", "ldb", "ldc"],
    do_not_specialize_on_alignment=["m", "n", "k", "lda", "ldb", "ldc"],
)
def hopper_tma_wgmma_kernel(
    a_desc,
    b_desc,
    c_ptr,
    m,
    n,
    k,
    lda,
    ldb,
    ldc,
    bm: gl.constexpr,
    bn: gl.constexpr,
    bk: gl.constexpr,
    stages: gl.constexpr,
    group_m: gl.constexpr,
):
    """Two-stage TMA/WGMMA GEMM; one warpgroup per CTA and no WS."""
    pid_m, pid_n = _schedule_cta(gl.program_id(0), m, n, bm, bn, group_m)
    a_stages = gl.allocate_shared_memory(gl.float16, [stages, bm, bk], _A_SHARED)
    b_stages = gl.allocate_shared_memory(gl.float16, [stages, bk, bn], _B_SHARED)
    barriers = hopper.mbarrier.allocate_mbarrier(batch=stages)

    # A barrier starts in phase 0.  These are CTA-wide state objects; the
    # ordinary CTA barrier makes initialization visible before the first TMA
    # issue.  A stage is reused only after its phase has been waited on and all
    # WGMMA reads from it have been retired below.
    for stage in gl.static_range(0, stages):
        hopper.mbarrier.init(barriers.index(stage), 1)
    # This is a single CTA: TMA's mbarrier operand uses the generic proxy,
    # so a CTA barrier publishes initialization to all participating threads.
    # A cluster-release initialization fence is for remote cluster access.
    gl.barrier()

    acc = gl.full([bm, bn], 0.0, gl.float32, _WGMMA)
    tiles_k = gl.cdiv(k, bk)

    # Prime stage 0.  The following iteration always issues prefetch(i+1)
    # before it starts WGMMA on i, so transfer and computation can overlap.
    phase = 0
    _tma_load_stage(
        a_desc,
        b_desc,
        a_stages.index(0),
        b_stages.index(0),
        barriers.index(0),
        pid_m,
        pid_n,
        0,
        bm,
        bn,
        bk,
    )

    tile = 0
    while tile < tiles_k:
        current = tile % stages
        current_barrier = barriers.index(current)
        current_a = a_stages.index(current)
        current_b = b_stages.index(current)

        # Completion is specific to the TMA stage and its phase.
        hopper.mbarrier.wait(current_barrier, phase, deps=(current_a, current_b))
        # Match the raw CUDA producer/consumer hand-off: all CTA threads see
        # the completed stage before any thread begins the next producer issue.
        gl.barrier()

        next_tile = tile + 1
        if next_tile < tiles_k:
            next_stage = next_tile % stages
            _tma_load_stage(
                a_desc,
                b_desc,
                a_stages.index(next_stage),
                b_stages.index(next_stage),
                barriers.index(next_stage),
                pid_m,
                pid_n,
                next_tile,
                bm,
                bn,
                bk,
            )

        # TMA and WGMMA use the same async proxy.  The barrier wait above
        # establishes the producer-to-consumer hand-off; an extra
        # fence_async_shared would not be part of the raw CUDA sequence.
        acc = _wgmma_stage(acc, current_a, current_b, bk)
        # A single dependency preserves the loop-carried accumulator's tensor
        # type.  The stage descriptors are direct operands of the immediately
        # preceding MMA operation, hence remain live through that dependency.
        acc = hopper.warpgroup_mma_wait(0, deps=(acc,))

        tile += 1
        # In this two-stage policy a circular mbarrier flips its phase after
        # the final stage has been consumed.  ``stages`` remains constexpr so
        # the control flow is fixed during lowering.
        if current == stages - 1:
            phase = 1 - phase

    rows = pid_m * bm + gl.arange(0, bm, gl.SliceLayout(1, _WGMMA))
    cols = pid_n * bn + gl.arange(0, bn, gl.SliceLayout(0, _WGMMA))
    row_grid = gl.expand_dims(rows, 1)
    col_grid = gl.expand_dims(cols, 0)
    gl.store(c_ptr + row_grid * ldc + col_grid, acc, mask=(row_grid < m) & (col_grid < n))


def _require_i32(*values: int) -> None:
    if any(value < 0 or value >= (1 << 31) for value in values):
        raise ValueError("logical dimensions and pitches must fit signed Int32")


def _validate_matrix(name: str, tensor: torch.Tensor, dtype: torch.dtype) -> None:
    if not tensor.is_cuda or tensor.ndim != 2 or tensor.dtype != dtype:
        raise TypeError(f"{name} must be a rank-2 CUDA {dtype} tensor")
    if tensor.stride(1) != 1 or tensor.stride(0) < tensor.shape[1]:
        raise ValueError(
            f"{name} must be a non-overlapping row-major tensor or padded row-major view"
        )
    if tensor.data_ptr() % 16:
        raise ValueError(f"{name}.data_ptr() must be 16-byte aligned for TMA")
    if tensor.stride(0) % 8:
        raise ValueError(f"{name}.stride(0) must be a multiple of eight elements for TMA")
    rows, cols = (int(x) for x in tensor.shape)
    max_offset = 0 if rows == 0 else (rows - 1) * tensor.stride(0) + cols
    _require_i32(rows, cols, int(tensor.stride(0)), int(tensor.numel()), max_offset)


def _validate_config(config: HopperGemmConfig) -> None:
    if config != COMMON_CONFIG:
        raise ValueError(
            "the advanced Hopper experiment currently has one audited 64x64x64/4-warp/2-stage policy"
        )


def _validate_inputs(
    a: torch.Tensor, b: torch.Tensor, out: torch.Tensor
) -> tuple[int, int, int, int, int, int]:
    _validate_matrix("a", a, torch.float16)
    _validate_matrix("b", b, torch.float16)
    _validate_matrix("out", out, torch.float32)
    if not (a.device == b.device == out.device):
        raise ValueError("a, b, and out must be on the same CUDA device")
    m, k = (int(x) for x in a.shape)
    kb, n = (int(x) for x in b.shape)
    if kb != k or tuple(out.shape) != (m, n):
        raise ValueError("expected a=(M,K), b=(K,N), out=(M,N)")
    if m == 0 or n == 0:
        raise ValueError("M and N must be nonzero because the CTA grid must be nonempty")
    return m, n, k, int(a.stride(0)), int(b.stride(0)), int(out.stride(0))


def _assert_disjoint(out: torch.Tensor, a: torch.Tensor, b: torch.Tensor) -> None:
    overlaps = getattr(torch._C, "_overlaps", None)
    if overlaps is None:
        raise RuntimeError("this PyTorch build lacks torch._C._overlaps")
    if overlaps(out, a) or overlaps(out, b):
        raise ValueError("out must not alias a or b")


def _descriptors(a: torch.Tensor, b: torch.Tensor) -> tuple[TensorDescriptor, TensorDescriptor]:
    # These descriptors contain raw pointers and are deliberately held only by
    # the prepared closure below, rather than a global cache that retains every
    # tensor seen in a shape sweep.
    a_desc = TensorDescriptor.from_tensor(a, [BM, BK], _A_SHARED, padding="zero")
    b_desc = TensorDescriptor.from_tensor(b, [BK, BN], _B_SHARED, padding="zero")
    return a_desc, b_desc


def _grid(m: int, n: int) -> tuple[int]:
    return (triton.cdiv(m, BM) * triton.cdiv(n, BN),)


def prepare_runner(
    a: torch.Tensor,
    b: torch.Tensor,
    out: torch.Tensor,
    *,
    config: HopperGemmConfig = COMMON_CONFIG,
) -> Callable[[], torch.Tensor]:
    """Prepare tensor/descriptor metadata; output remains caller allocated.

    The NVIDIA launcher encodes the opaque tensor maps per invocation. Use
    graph replay for kernel comparisons; ordinary event intervals also see
    any host dispatch gaps. Python descriptor owners are retained here.
    """
    _validate_config(config)
    m, n, k, lda, ldb, ldc = _validate_inputs(a, b, out)
    _assert_disjoint(out, a, b)
    capability = torch.cuda.get_device_capability(a.device)
    if capability[0] != 9:
        raise RuntimeError(
            "this TMA+WGMMA experiment requires Hopper SM90a (H100-class), not a fallback GPU"
        )
    a_desc, b_desc = _descriptors(a, b)

    def run() -> torch.Tensor:
        global LAST_COMPILED, OBSERVED_FAILURE
        # Keep raw-pointer descriptor storage alive through asynchronous launch.
        _keepalive = (a, b, out, a_desc, b_desc)
        try:
            LAST_COMPILED = hopper_tma_wgmma_kernel[_grid(m, n)](
                a_desc,
                b_desc,
                out,
                m,
                n,
                k,
                lda,
                ldb,
                ldc,
                bm=config.bm,
                bn=config.bn,
                bk=config.bk,
                stages=config.num_stages,
                group_m=config.group_m,
                num_warps=config.num_warps,
                num_stages=config.num_stages,
            )
        except Exception as exc:
            OBSERVED_FAILURE = {
                "phase": "runtime_compile_or_launch",
                "type": type(exc).__name__,
                "message": str(exc),
            }
            raise
        _ = _keepalive
        return out

    return run


def launch(
    a: torch.Tensor,
    b: torch.Tensor,
    out: torch.Tensor,
    *,
    config: HopperGemmConfig = COMMON_CONFIG,
) -> torch.Tensor:
    """One-shot convenience wrapper; benchmark a prepared closure instead."""
    return prepare_runner(a, b, out, config=config)()


def export_metadata(directory: str | Path) -> dict[str, Any]:
    """Export artifacts only after a successful compile/launch; never recompiles."""
    if LAST_COMPILED is None:
        raise RuntimeError("kernel has not been compiled")
    destination = Path(directory)
    destination.mkdir(parents=True, exist_ok=True)
    asm = getattr(LAST_COMPILED, "asm", {})
    files: dict[str, str] = {}
    for name, artifact in asm.items():
        suffix = "cubin" if name == "cubin" else name
        path = destination / f"hopper_tma_wgmma.{suffix}"
        path.write_bytes(artifact) if isinstance(artifact, bytes) else path.write_text(
            str(artifact)
        )
        files[name] = str(path)
    metadata = {
        "config": asdict(COMMON_CONFIG),
        "artifacts": files,
        "compiled_metadata": str(getattr(LAST_COMPILED, "metadata", None)),
    }
    (destination / "metadata.json").write_text(json.dumps(metadata, indent=2, sort_keys=True))
    return metadata


def compile_offline(directory: str | Path) -> Any:
    """Attempt Gluon's AST path for SM90a and archive its generated IR/PTX.

    Triton's CUDA backend maps capability 90 to ``sm_90a`` when generating
    PTX.  This routine performs no allocation or launch.  A compiler failure
    is deliberately persisted verbatim and re-raised: callers must not infer a
    TMA/WGMMA fallback from a missing artifact.
    """
    global LAST_COMPILED, OBSERVED_FAILURE
    from triton.backends.compiler import GPUTarget

    # ``ASTSource`` defaults to the regular Triton frontend.  Gluon needs its
    # own source wrapper: it installs ``ttg.num-warps``/target attributes
    # before AST lowering verifies NVMMA layouts.
    from triton.experimental.gluon._runtime import GluonASTSource

    destination = Path(directory)
    destination.mkdir(parents=True, exist_ok=True)
    descriptor_type = (
        "tensordesc<fp16[64,64],"
        "NVMMASharedLayout(swizzle_byte_width=128, element_bitwidth=16, "
        "rank=2, transposed=False, fp4_padded=False, cga_layout=[])>"
    )
    signature = {
        "a_desc": descriptor_type,
        "b_desc": descriptor_type,
        "c_ptr": "*fp32",
        "m": "i32",
        "n": "i32",
        "k": "i32",
        "lda": "i32",
        "ldb": "i32",
        "ldc": "i32",
        "bm": "constexpr",
        "bn": "constexpr",
        "bk": "constexpr",
        "stages": "constexpr",
        "group_m": "constexpr",
    }
    try:
        compiled = triton.compile(
            GluonASTSource(
                hopper_tma_wgmma_kernel,
                signature=signature,
                constexprs={
                    "bm": COMMON_CONFIG.bm,
                    "bn": COMMON_CONFIG.bn,
                    "bk": COMMON_CONFIG.bk,
                    "stages": COMMON_CONFIG.num_stages,
                    "group_m": COMMON_CONFIG.group_m,
                },
                # The public runner rejects unaligned A/B/C base pointers.
                # Keep the offline IR subject to the same 16-B pointer fact as
                # a real JIT launch, rather than inventing vector alignment.
                attrs={
                    (0,): [["tt.divisibility", 16]],
                    (1,): [["tt.divisibility", 16]],
                    (2,): [["tt.divisibility", 16]],
                },
            ),
            target=GPUTarget("cuda", 90, 32),
            options={"num_warps": NUM_WARPS, "num_stages": NUM_STAGES},
        )
    except Exception as exc:
        OBSERVED_FAILURE = {
            "phase": "offline_ast_compile",
            "type": type(exc).__name__,
            "message": str(exc),
        }
        (destination / "offline_compile_failure.txt").write_text(f"{type(exc).__name__}: {exc}\n")
        raise
    LAST_COMPILED = compiled
    for name, artifact in compiled.asm.items():
        path = destination / f"hopper_tma_wgmma.{('cubin' if name == 'cubin' else name)}"
        path.write_bytes(artifact) if isinstance(artifact, bytes) else path.write_text(
            str(artifact)
        )
    # Do not leave an earlier failed exploratory compile looking like the
    # outcome of this invocation in a private artifact directory.
    (destination / "offline_compile_failure.txt").unlink(missing_ok=True)
    (destination / "status.txt").write_text(
        "OK: GluonASTSource offline compilation completed for sm_90a; "
        "inspect hopper_tma_wgmma.ttgir and .ptx for the emitted path.\n"
    )
    return compiled
