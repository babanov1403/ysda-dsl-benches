"""Lazy loader for the raw CUDA Hopper TMA + WGMMA GEMM prototype.

Importing this module is CPU-only: it neither initialises CUDA nor asks Ninja to
compile.  ``prepare(a, b, out)`` is the explicit preparation boundary; the
returned callable launches prebuilt maps on the current PyTorch stream.
"""

from __future__ import annotations

import os
from functools import lru_cache
from hashlib import sha256
from importlib.util import find_spec
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
RAW_SOURCE = HERE / "cuda_gemm.cu"
BINDING_SOURCE = HERE / "cuda_binding.cu"
BUILD_ROOT = HERE.parent / ".artifacts" / "advanced" / "torch_extensions"

CUDA_FLAGS = (
    "-O3",
    "-lineinfo",
    # Build native SM90a code and retain a compute_90a PTX image.  There is no
    # --use_fast_math flag; the kernel itself explicitly uses FP16->FP32 WGMMA,
    # not TF32 instructions.
    "-gencode=arch=compute_90a,code=sm_90a",
    "-gencode=arch=compute_90a,code=compute_90a",
)


def _source_digest() -> str:
    digest = sha256()
    for source in (RAW_SOURCE, BINDING_SOURCE):
        digest.update(source.name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(source.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()[:16]


def _cutlass_include_dir() -> Path:
    """Locate TileLang's bundled CUTLASS headers without importing TileLang."""
    spec = find_spec("tilelang")
    if spec is None or spec.origin is None:
        raise RuntimeError("tilelang is required for its bundled CUTLASS headers")
    candidate = Path(spec.origin).resolve().parent / "3rdparty" / "cutlass" / "include"
    if not candidate.is_dir():
        raise RuntimeError(f"TileLang CUTLASS headers not found: {candidate}")
    return candidate


@lru_cache(maxsize=1)
def load_extension():
    """Compile/load only after explicit call; module import does not touch CUDA."""
    from torch.utils.cpp_extension import load

    digest = _source_digest()
    build_directory = BUILD_ROOT / digest
    build_directory.mkdir(parents=True, exist_ok=True)
    # cpp_extension consults MAX_JOBS when it launches Ninja.  Keep this build
    # to one compiler process rather than inheriting an uncontrolled value.
    os.environ["MAX_JOBS"] = "1"
    return load(
        name=f"nlogvi_advanced_tma_wgmma_{digest}",
        sources=[str(BINDING_SOURCE)],
        extra_cflags=["-O3"],
        extra_cuda_cflags=list(CUDA_FLAGS),
        # cuTensorMapEncodeTiled/cuGetErrorString are CUDA Driver API symbols.
        extra_ldflags=["-lcuda"],
        extra_include_paths=[str(HERE), str(_cutlass_include_dir())],
        with_cuda=True,
        build_directory=str(build_directory),
        verbose=False,
    )


class PreparedRunner:
    """Retains A/B/out and prebuilt TMA maps; calling it performs no allocation."""

    def __init__(self, a: torch.Tensor, b: torch.Tensor, out: torch.Tensor) -> None:
        module = load_extension()
        # Keep explicit Python references in addition to the C++ tensor handles:
        # preparing maps is valid only while these allocations stay alive/stable.
        self.a = a
        self.b = b
        self.out = out
        self._module = module
        self._runner = module.PreparedRunner(a, b, out)

    def run(self) -> torch.Tensor:
        return self._runner.run()

    __call__ = run

    def resources(self) -> dict[str, object]:
        return dict(self._runner.resources())

    @property
    def assembly_path(self) -> Path:
        """Loaded extension path for external cuobjdump/nvdisasm inspection."""
        return Path(self._module.__file__)


def prepare(a: torch.Tensor, b: torch.Tensor, out: torch.Tensor) -> PreparedRunner:
    """Prepare a caller-owned FP16/FP16/FP32 GEMM; never allocates ``out``."""
    return PreparedRunner(a, b, out)
