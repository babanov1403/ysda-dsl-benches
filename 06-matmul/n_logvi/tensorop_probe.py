"""Compile one licensed NVIDIA CuTe tensorop example specialization and save evidence."""
import json
import sys
import statistics
from pathlib import Path

import torch
import cutlass
import cutlass.cute as cute
from cutlass.base_dsl.compiler import DumpDir
from cutlass.cute.runtime import from_dlpack

HERE = Path(__file__).resolve().parent
ARTIFACTS = HERE / ".artifacts" / "cute_gemm"
sys.path.insert(0, str(HERE / "vendor"))
from tensorop_gemm import TensorOpGemm

torch.cuda.set_per_process_memory_fraction(0.05)


def tensor(mode0, mode1, dtype):
    # Layout is mode0-major after the permutation, matching the official runner.
    return torch.empty((1, mode1, mode0), device="cuda", dtype=dtype).normal_().permute(2, 1, 0)


records = []
ARTIFACTS.mkdir(parents=True, exist_ok=True)
for m, n, k in ((128, 128, 128), (256, 256, 256), (512, 512, 512)):
    a, b, c = tensor(m, k, torch.float16), tensor(n, k, torch.float16), tensor(m, n, torch.float16)
    ma, mb, mc = (from_dlpack(x, assumed_align=16) for x in (a, b, c))
    kernel = TensorOpGemm(cutlass.Float16, cutlass.Float16, cutlass.Float32, (2, 2, 1))
    with DumpDir(str(ARTIFACTS / f"tensorop_compile_{m}x{n}x{k}")):
        compiled = cute.compile[cute.KeepPTX, cute.KeepCUBIN](kernel, ma, mb, mc)
    compiled(ma, mb, mc)
    torch.cuda.synchronize()
    reference = torch.einsum("mkl,nkl->mnl", a.float(), b.float()).half()
    torch.testing.assert_close(c, reference, rtol=1e-3, atol=1e-3)
    for _ in range(3): compiled(ma, mb, mc)
    torch.cuda.synchronize()
    samples = []
    for _ in range(7):
        start, end = torch.cuda.Event(True), torch.cuda.Event(True)
        start.record(); compiled(ma, mb, mc); end.record(); end.synchronize()
        samples.append(start.elapsed_time(end) * 1000)
    records.append({"shape": [m, n, k], "median_us": statistics.median(samples),
                    "samples_us": samples, "tflops": 2*m*n*k/(statistics.median(samples)*1e6)})
    if (m, n, k) == (128, 128, 128):
        (ARTIFACTS / "tensorop_cpasync_mma.ptx").write_text(compiled.__ptx__)
        (ARTIFACTS / "tensorop_cpasync_mma.cubin").write_bytes(compiled.__cubin__)
summary = {"correctness": "passed", "ptx_has_cp_async": "cp.async" in compiled.__ptx__,
           "ptx_has_mma_sync": "mma.sync" in compiled.__ptx__, "timing": records,
           "timing_method": "CUDA events; direct launches (not CUDA graph)"}
(ARTIFACTS / "tensorop_cpasync_mma.json").write_text(json.dumps(summary, indent=2))
print(json.dumps(summary))
