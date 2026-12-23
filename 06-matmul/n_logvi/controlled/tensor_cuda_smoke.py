"""Compile and correctness-smoke the controlled Tensor Core GEMM baseline.

This is not a benchmark.  The reference is FP64 matmul of the exact FP16
inputs, while the kernel intentionally accumulates in FP32 Tensor Cores.
"""

from __future__ import annotations

from pathlib import Path

import torch
from torch.utils.cpp_extension import load

SOURCE = Path(__file__).with_name("tensor_cuda.cu")


def load_extension():
    return load(
        name="nlogvi_controlled_tensor_gemm_cuda",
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
    torch.cuda.set_per_process_memory_fraction(0.05, device_index)
    extension = load_extension()
    print(f"resources {extension.resources()}")

    # First shape is aligned; the other two exercise M/N/K zero filling.
    for m, n, k in ((32, 16, 16), (33, 19, 23), (65, 17, 35)):
        a_cpu = torch.randn((m, k), dtype=torch.float16)
        b_cpu = torch.randn((k, n), dtype=torch.float16)
        reference = (a_cpu.double() @ b_cpu.double()).float()
        a = a_cpu.to(device)
        b = b_cpu.to(device)
        out = torch.empty((m, n), device=device, dtype=torch.float32)
        extension.launch(a, b, out)
        torch.cuda.synchronize()
        torch.testing.assert_close(out.cpu(), reference, rtol=2e-3, atol=2e-2)
        print(f"ok shape=({m}, {n}, {k})")


if __name__ == "__main__":
    main()
