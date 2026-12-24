"""High-level Triton GEMM with pointer and TMA-descriptor paths.

This module is intentionally separate from ``controlled``: it is an
automatic-layout ``tl.dot`` experiment, not a lane-/instruction-matched CUDA
baseline.  Both paths use the same CTA scheduling rule and write into a
caller-preallocated FP32 output.  They accept row-major logical matrices with
padding between rows (``stride(1) == 1``); no output allocation occurs here.
"""

from __future__ import annotations

import json
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import torch
import triton
import triton.language as tl
from triton.tools.tensor_descriptor import TensorDescriptor

Mode = Literal["pointer", "tma"]


@dataclass(frozen=True)
class GemmConfig:
    """Explicit compile-time policy; there is deliberately no autotuner."""

    bm: int = 64
    bn: int = 64
    bk: int = 64
    num_warps: int = 4
    num_stages: int = 2
    group_m: int = 1
    warp_specialize: bool = False
    alignment_proof: bool = False


COMMON_CONFIG = GemmConfig()
LAST_COMPILED: dict[tuple[Mode, GemmConfig], Any] = {}
OBSERVED_FAILURES: dict[tuple[Mode, GemmConfig], dict[str, str]] = {}

# A descriptor contains a raw device pointer.  Retaining A/B with it prevents
# an allocator reuse from making a cached descriptor refer to dead storage.
# It is deliberately bounded: shape sweeps must not retain all prior inputs.
_DESCRIPTOR_CACHE_MAX_ENTRIES = 2
_DESCRIPTOR_CACHE: OrderedDict[tuple[Any, ...], tuple[torch.Tensor, torch.Tensor, Any, Any]] = (
    OrderedDict()
)


@triton.jit
def _schedule_cta(
    pid,
    m,
    n,
    BM: tl.constexpr,
    BN: tl.constexpr,
    GROUP_M: tl.constexpr,
):
    """One CTA ordering used verbatim by pointer and descriptor kernels."""
    tiles_m = tl.cdiv(m, BM)
    tiles_n = tl.cdiv(n, BN)
    group_width = GROUP_M * tiles_n
    group_id = pid // group_width
    first_m = group_id * GROUP_M
    group_size = tl.minimum(tiles_m - first_m, GROUP_M)
    pid_m = first_m + (pid % group_width) % group_size
    pid_n = (pid % group_width) // group_size
    return pid_m, pid_n


@triton.jit(
    do_not_specialize=("m", "n", "k", "lda", "ldb", "ldc"),
    do_not_specialize_on_alignment=("m", "n", "k", "lda", "ldb", "ldc"),
)
def _pointer_dot_gemm(
    a_ptr,
    b_ptr,
    c_ptr,
    m,
    n,
    k,
    lda,
    ldb,
    ldc,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    GROUP_M: tl.constexpr,
    PIPE_STAGES: tl.constexpr,
    WARP_SPECIALIZE: tl.constexpr,
    ALIGNED_KN: tl.constexpr,
):
    # Row pitches satisfy this for every accepted input, including tails.
    # Contiguous logical extents need a separate, host-checked proof because
    # a mask ending at an odd K/N is not uniform across a vector of FP16s.
    # Encode the checked invariant as arithmetic as well: hints attached to a
    # function block argument are not retained by every compiler pass. These
    # round-down operations are identities under the host's stride contract.
    lda = (lda // 8) * 8
    ldb = (ldb // 8) * 8
    ldc = (ldc // 8) * 8
    if ALIGNED_KN:
        k = (k // 8) * 8
        n = (n // 8) * 8
    pid_m, pid_n = _schedule_cta(tl.program_id(0), m, n, BM, BN, GROUP_M)
    rows = pid_m * BM + tl.arange(0, BM)
    cols = pid_n * BN + tl.arange(0, BN)
    k_offsets = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), tl.float32)

    for k_tile in tl.range(
        0, tl.cdiv(k, BK), num_stages=PIPE_STAGES, warp_specialize=WARP_SPECIALIZE
    ):
        kk = k_tile * BK + k_offsets
        a = tl.load(
            a_ptr + rows[:, None] * lda + kk[None, :],
            mask=(rows[:, None] < m) & (kk[None, :] < k),
            other=0.0,
        )
        b = tl.load(
            b_ptr + kk[:, None] * ldb + cols[None, :],
            mask=(kk[:, None] < k) & (cols[None, :] < n),
            other=0.0,
        )
        acc = tl.dot(a, b, acc)

    tl.store(
        c_ptr + rows[:, None] * ldc + cols[None, :],
        acc,
        mask=(rows[:, None] < m) & (cols[None, :] < n),
    )


@triton.jit(
    do_not_specialize=("m", "n", "k", "lda", "ldb", "ldc"),
    do_not_specialize_on_alignment=("m", "n", "k", "lda", "ldb", "ldc"),
)
def _tma_dot_gemm(
    a_desc,
    b_desc,
    c_ptr,
    m,
    n,
    k,
    lda,
    ldb,
    ldc,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    GROUP_M: tl.constexpr,
    PIPE_STAGES: tl.constexpr,
    WARP_SPECIALIZE: tl.constexpr,
):
    # A/B strides are encoded in their descriptors.  lda/ldb remain runtime
    # ABI values and document/validate the descriptor contract on the host;
    # ldc is directly used for the independently padded output view.
    tl.assume(lda >= k)
    tl.assume(ldb >= n)
    tl.assume(ldc >= n)
    pid_m, pid_n = _schedule_cta(tl.program_id(0), m, n, BM, BN, GROUP_M)
    acc = tl.zeros((BM, BN), tl.float32)
    for k_tile in tl.range(
        0, tl.cdiv(k, BK), num_stages=PIPE_STAGES, warp_specialize=WARP_SPECIALIZE
    ):
        # TensorDescriptor padding='zero' makes tiles beyond M/N/K zero-filled.
        a = a_desc.load([pid_m * BM, k_tile * BK])
        b = b_desc.load([k_tile * BK, pid_n * BN])
        acc = tl.dot(a, b, acc)

    rows = pid_m * BM + tl.arange(0, BM)
    cols = pid_n * BN + tl.arange(0, BN)
    tl.store(
        c_ptr + rows[:, None] * ldc + cols[None, :],
        acc,
        mask=(rows[:, None] < m) & (cols[None, :] < n),
    )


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
        raise ValueError(f"{name}.data_ptr() must be 16-byte aligned")
    if tensor.stride(0) % 8:
        raise ValueError(f"{name}.stride(0) must be a multiple of 8 elements")
    rows, cols = (int(value) for value in tensor.shape)
    # Pointer arithmetic in these kernels is i32; logical numel alone does
    # not bound an index for a heavily padded view.
    max_element_offset = 0 if rows == 0 else (rows - 1) * tensor.stride(0) + cols
    _require_int32(rows, cols, tensor.stride(0), tensor.numel(), max_element_offset)


def _validate_inputs(
    a: torch.Tensor, b: torch.Tensor, out: torch.Tensor
) -> tuple[int, int, int, int, int, int]:
    _validate_matrix("a", a, torch.float16)
    _validate_matrix("b", b, torch.float16)
    _validate_matrix("out", out, torch.float32)
    if not (a.device == b.device == out.device):
        raise ValueError("a, b, and out must be on the same CUDA device")
    m, k = (int(value) for value in a.shape)
    kb, n = (int(value) for value in b.shape)
    if kb != k or tuple(out.shape) != (m, n):
        raise ValueError("expected a=(M,K), b=(K,N), out=(M,N)")
    if m == 0 or n == 0:
        raise ValueError("M and N must be positive because Triton needs a non-empty grid")
    return m, n, k, int(a.stride(0)), int(b.stride(0)), int(out.stride(0))


def _validate_config(config: GemmConfig) -> None:
    if (
        min(config.bm, config.bn, config.bk, config.num_warps, config.num_stages, config.group_m)
        < 1
    ):
        raise ValueError("all GemmConfig sizes must be positive")
    if config.bk % 16:
        raise ValueError("BK must be a multiple of 16 for FP16 tl.dot")


def _descriptor_key(a: torch.Tensor, b: torch.Tensor, config: GemmConfig) -> tuple[Any, ...]:
    return (
        a.device.index,
        a.data_ptr(),
        tuple(a.shape),
        tuple(a.stride()),
        b.data_ptr(),
        tuple(b.shape),
        tuple(b.stride()),
        config.bm,
        config.bn,
        config.bk,
    )


def _descriptors(a: torch.Tensor, b: torch.Tensor, config: GemmConfig) -> tuple[Any, Any]:
    key = _descriptor_key(a, b, config)
    cached = _DESCRIPTOR_CACHE.get(key)
    if cached is None:
        # Descriptor construction captures pointer + logical shape + actual
        # padded strides. Keep the backing tensors alive with the descriptors.
        cached = (
            a,
            b,
            TensorDescriptor.from_tensor(a, [config.bm, config.bk], padding="zero"),
            TensorDescriptor.from_tensor(b, [config.bk, config.bn], padding="zero"),
        )
        _DESCRIPTOR_CACHE[key] = cached
        while len(_DESCRIPTOR_CACHE) > _DESCRIPTOR_CACHE_MAX_ENTRIES:
            _DESCRIPTOR_CACHE.popitem(last=False)
    else:
        _DESCRIPTOR_CACHE.move_to_end(key)
    return cached[2], cached[3]


def clear_descriptor_cache() -> None:
    """Release retained descriptor/input pairs not owned by a prepared runner.

    A descriptor's raw address is valid only while its input tensor remains
    alive.  The bounded global LRU retains at most two pairs for reuse across
    launches; callers that finish a shape sweep can explicitly release even
    those references with this function.  Existing prepared closures retain
    their own descriptor/input pair and therefore remain safe to call.
    """
    _DESCRIPTOR_CACHE.clear()


def _grid(m: int, n: int, config: GemmConfig) -> tuple[int]:
    return (triton.cdiv(m, config.bm) * triton.cdiv(n, config.bn),)


def _assert_output_disjoint(out: torch.Tensor, *inputs: torch.Tensor) -> None:
    overlaps = getattr(torch._C, "_overlaps", None)
    if overlaps is None:
        raise RuntimeError("this PyTorch build lacks torch._C._overlaps for alias safety")
    for name, tensor in zip(("a", "b"), inputs, strict=True):
        if overlaps(out, tensor):
            raise ValueError(f"out must not overlap {name}; GEMM has no in-place aliasing contract")


def _record_observed_failure(key: tuple[Mode, GemmConfig], phase: str, exc: Exception) -> None:
    """Record an observed failure without inferring a platform capability."""
    OBSERVED_FAILURES[key] = {
        "status": "observed_failure",
        "phase": phase,
        "exception_type": type(exc).__name__,
        "message": str(exc),
    }


def prepare_runner(
    a: torch.Tensor,
    b: torch.Tensor,
    out: torch.Tensor,
    *,
    mode: Mode = "pointer",
    config: GemmConfig = COMMON_CONFIG,
) -> Callable[[], torch.Tensor]:
    """Prepare a reusable launch closure without launching or allocating output.

    ``a``, ``b`` and ``out`` may be padded row-major views. Their physical
    leading dimensions are passed as runtime Int32 scalars; descriptor mode
    additionally embeds the A/B stride in each retained TensorDescriptor.

    Call this outside a timed region, warm the returned closure separately,
    then benchmark only that closure. Host validation and Python descriptor
    construction are outside the call. The NVIDIA launcher still encodes an
    opaque tensor map per TMA launch, so ordinary CUDA-event intervals can
    contain those host gaps; graph replay isolates the captured GPU work.
    The closure strongly keeps
    descriptor-backed A/B alive even if the bounded global descriptor LRU is
    later cleared or evicts its entry.
    """
    if mode not in {"pointer", "tma"}:
        raise ValueError("mode must be 'pointer' or 'tma'")
    _validate_config(config)
    m, n, k, lda, ldb, ldc = _validate_inputs(a, b, out)
    _assert_output_disjoint(out, a, b)
    if mode == "tma" and torch.cuda.get_device_capability(a.device)[0] < 9:
        raise RuntimeError("TMA descriptor mode requires an SM90-or-newer CUDA device")

    key = (mode, config)
    kernel = _pointer_dot_gemm
    arguments: tuple[Any, ...] = (a, b, out, m, n, k, lda, ldb, ldc)
    keepalive: tuple[torch.Tensor, ...] = (a, b, out)
    extra_constants = {}
    if mode == "pointer":
        extra_constants["ALIGNED_KN"] = config.alignment_proof and k % 8 == 0 and n % 8 == 0
    if mode == "tma":
        a_desc, b_desc = _descriptors(a, b, config)
        kernel = _tma_dot_gemm
        arguments = (a_desc, b_desc, out, m, n, k, lda, ldb, ldc)
        keepalive = (a, b, out)

    def run() -> torch.Tensor:
        # Reference the tuple explicitly: descriptor addresses must remain
        # valid for the duration of every asynchronous launch.
        _ = keepalive
        try:
            compiled = kernel[_grid(m, n, config)](
                *arguments,
                BM=config.bm,
                BN=config.bn,
                BK=config.bk,
                GROUP_M=config.group_m,
                PIPE_STAGES=config.num_stages,
                WARP_SPECIALIZE=config.warp_specialize,
                num_warps=config.num_warps,
                num_stages=config.num_stages,
                **extra_constants,
            )
        except Exception as exc:
            _record_observed_failure(key, "runtime_compile_or_launch", exc)
            raise
        LAST_COMPILED[key] = compiled
        return out

    return run


def launch(
    a: torch.Tensor,
    b: torch.Tensor,
    out: torch.Tensor,
    *,
    mode: Mode = "pointer",
    config: GemmConfig = COMMON_CONFIG,
) -> torch.Tensor:
    """One-shot convenience wrapper; benchmarking should use ``prepare_runner``."""
    return prepare_runner(a, b, out, mode=mode, config=config)()


def export_metadata(mode: Mode, config: GemmConfig, directory: str | Path) -> dict[str, Any]:
    """Persist already-produced Triton IR/PTX/CUBIN and compact metadata.

    This function never compiles or launches. Invoke it only after ``launch``.
    """
    key = (mode, config)
    if key not in LAST_COMPILED:
        raise RuntimeError(f"configuration {key!r} has not been launched")
    compiled = LAST_COMPILED[key]
    destination = Path(directory)
    destination.mkdir(parents=True, exist_ok=True)
    asm = getattr(compiled, "asm", {})
    written: dict[str, str] = {}
    for name, artifact in asm.items():
        suffix = "cubin" if name == "cubin" else name
        path = destination / f"kernel.{suffix}"
        if isinstance(artifact, bytes):
            path.write_bytes(artifact)
        else:
            path.write_text(str(artifact))
        written[name] = str(path)
    metadata = {
        "mode": mode,
        "config": asdict(config),
        "artifacts": written,
        "compiled_metadata": str(getattr(compiled, "metadata", None)),
        # A compiler transformation may add physical warps beyond the launch
        # option: e.g. Hopper TMA warp specialization adds producer/consumer
        # groups. Keep the emitted resource policy distinct from the request.
        "compiler_resource_metadata": {
            name: getattr(compiled.metadata, name, None)
            for name in ("arch", "num_warps", "num_ctas", "num_stages", "shared", "maxnreg")
        },
    }
    (destination / "metadata.json").write_text(json.dumps(metadata, indent=2, sort_keys=True))
    return metadata


def _offline_constexprs(config: GemmConfig) -> dict[str, int | bool]:
    return {
        "BM": config.bm,
        "BN": config.bn,
        "BK": config.bk,
        "GROUP_M": config.group_m,
        "PIPE_STAGES": config.num_stages,
        "WARP_SPECIALIZE": config.warp_specialize,
    }


def _offline_compile(
    mode: Mode,
    kernel,
    signature: dict[str, str],
    config: GemmConfig,
    extra_constants: dict[str, int | bool] | None = None,
):
    """Compile one AST source for SM90, without allocating or launching a GPU tensor."""
    _validate_config(config)
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    source = ASTSource(
        kernel,
        signature=signature,
        constexprs={**_offline_constexprs(config), **(extra_constants or {})},
        # Match the pointer attributes that the real JIT obtains from these
        # wrappers' validated 16-byte-aligned tensors. Without them an offline
        # compile models a weaker ABI and can miss vector/async-load lowering.
        attrs={
            (kernel.arg_names.index(name),): [["tt.divisibility", 16]]
            for name in ("a_ptr", "b_ptr", "c_ptr")
            if name in signature
        },
    )
    try:
        compiled = triton.compile(
            source,
            target=GPUTarget("cuda", 90, 32),
            options={"num_warps": config.num_warps, "num_stages": config.num_stages},
        )
    except Exception as exc:
        _record_observed_failure((mode, config), "offline_ast_compile", exc)
        raise
    LAST_COMPILED[(mode, config)] = compiled
    return compiled


def compile_pointer_offline(config: GemmConfig = COMMON_CONFIG, *, aligned_kn: bool = False):
    """Compile the pointer path without a tensor allocation or launch.

    ``aligned_kn=True`` compiles the variant for K/N multiples of eight. Real
    launches only select it after checking actual tensor dimensions; this
    offline ABI does not imply it is legal for an arbitrary logical tail.
    """
    if aligned_kn and not config.alignment_proof:
        raise ValueError("aligned_kn=True requires config.alignment_proof=True")
    return _offline_compile(
        "pointer",
        _pointer_dot_gemm,
        {
            "a_ptr": "*fp16",
            "b_ptr": "*fp16",
            "c_ptr": "*fp32",
            "m": "i32",
            "n": "i32",
            "k": "i32",
            "lda": "i32",
            "ldb": "i32",
            "ldc": "i32",
            "BM": "constexpr",
            "BN": "constexpr",
            "BK": "constexpr",
            "GROUP_M": "constexpr",
            "PIPE_STAGES": "constexpr",
            "WARP_SPECIALIZE": "constexpr",
            "ALIGNED_KN": "constexpr",
        },
        config,
        {"ALIGNED_KN": aligned_kn},
    )


def compile_tma_offline(config: GemmConfig = COMMON_CONFIG):
    """Compile the descriptor/TMA AST ABI for SM90 without a tensor or launch.

    The ``tensordesc`` signatures encode the FP16 descriptor tile shapes. This
    validates descriptor lowering independently of constructing a descriptor
    from a live PyTorch tensor; the latter remains host work in
    ``prepare_runner`` because it must capture actual pointers and strides.
    """
    a_desc = f"tensordesc<fp16[{config.bm},{config.bk}]>"
    b_desc = f"tensordesc<fp16[{config.bk},{config.bn}]>"
    return _offline_compile(
        "tma",
        _tma_dot_gemm,
        {
            "a_desc": a_desc,
            "b_desc": b_desc,
            "c_ptr": "*fp32",
            "m": "i32",
            "n": "i32",
            "k": "i32",
            "lda": "i32",
            "ldb": "i32",
            "ldc": "i32",
            "BM": "constexpr",
            "BN": "constexpr",
            "BK": "constexpr",
            "GROUP_M": "constexpr",
            "PIPE_STAGES": "constexpr",
            "WARP_SPECIALIZE": "constexpr",
        },
        config,
    )
