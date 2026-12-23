"""Compile and correctness-smoke the controlled CUDA GEMM extension.

This is deliberately not a benchmark.  It checks the three stages on ordinary
and tail shapes against a float64 CPU reference, then leaves timing to the
common controlled harness.
"""

from __future__ import annotations

from pathlib import Path

import torch
from torch.utils.cpp_extension import load

SOURCE = Path(__file__).with_name("cuda.cu")
STAGES = (
    "direct",
    "shared",
    "register",
    "async4_wait",
    "async4_pipeline",
    "async16_wait",
    "async16_pipeline",
)


def load_extension():
    return load(
        name="nlogvi_controlled_gemm_cuda",
        sources=[str(SOURCE)],
        extra_cuda_cflags=[
            "-O3",
            "--fmad=true",
            "-lineinfo",
            "-gencode=arch=compute_90a,code=[sm_90a,compute_90a]",
        ],
        verbose=True,
    )


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required")

    device_index = torch.cuda.current_device()
    device = torch.device("cuda", device_index)
    # Keep this diagnostic from reserving a material fraction of the shared H100.
    torch.cuda.set_per_process_memory_fraction(0.05, device_index)
    extension = load_extension()
    for stage in STAGES:
        print(f"resources stage={stage} {extension.resources(stage)}")
    # One regular and two non-divisible cases exercise both kinds of tails.
    for m, n, k in ((16, 16, 16), (17, 19, 23), (65, 67, 35)):
        a_cpu = torch.randn((m, k), dtype=torch.float32)
        b_cpu = torch.randn((k, n), dtype=torch.float32)
        reference = (a_cpu.double() @ b_cpu.double()).float()
        a = a_cpu.to(device)
        b = b_cpu.to(device)
        for stage in STAGES:
            out = torch.empty((m, n), device=device, dtype=torch.float32)
            extension.launch(a, b, out, stage)
            torch.cuda.synchronize()
            torch.testing.assert_close(out.cpu(), reference, rtol=2e-4, atol=2e-4)
            print(f"ok stage={stage} shape=({m}, {n}, {k})")


if __name__ == "__main__":
    main()
