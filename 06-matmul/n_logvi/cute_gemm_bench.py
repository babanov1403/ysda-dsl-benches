#!/usr/bin/env python3
"""Compile, verify and briefly time the CuTe GEMM learning ladder on CUDA.

This program intentionally uses small, bounded experiments: GPU 1 is shared.
Run under ``flock /tmp/nlogvi-h100-experiments.lock`` on the H100 host.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

import torch
import cuda.bindings.driver as cuda
import cutlass.cute as cute
from cutlass.base_dsl.compiler import DumpDir
from cutlass.cute.runtime import from_dlpack

import cute_gemm
from h100_tools import bench, features, gpu_snapshot


def compile_variant(kernel, a, b, c, dump_dir: Path):
    """Compile one exact CuTe specialization; wrappers remain alive for launch."""
    wrapped = [from_dlpack(x, assumed_align=16) for x in (a, b, c)]
    # KeepPTX/CUBIN makes the generated code inspectable after this process.
    dump_dir.mkdir(parents=True, exist_ok=True)
    with DumpDir(str(dump_dir)):
        compiled = cute.compile[cute.KeepPTX, cute.KeepCUBIN](kernel, *wrapped)
    return compiled, wrapped


def save_cute_assembly(compiled, directory: Path):
    """Persist exactly the binary timed, plus conservative static instruction counts."""
    from common.asm import cubin_asm

    directory.mkdir(parents=True, exist_ok=True)
    listing = cubin_asm({"ptx": compiled.__ptx__, "cubin": compiled.__cubin__})
    (directory / "kernel.ptx").write_text(listing["ptx"])
    (directory / "kernel.sass").write_text(listing["sass"])
    metadata = {"ptx_features_static": features(compiled.__ptx__)}
    (directory / "resources.json").write_text(json.dumps(metadata, indent=2))
    return metadata


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--shape", default="512,512,512", help="M,N,K; all dimensions <= 2048")
    parser.add_argument("--artifact-dir", default=".artifacts/cute_gemm")
    parser.add_argument("--naive", action="store_true", help="also run slow direct-global baseline (<=256 only)")
    args = parser.parse_args()
    m, n, k = map(int, args.shape.split(","))
    if max(m, n, k) > 2048:
        raise ValueError("shared-host guard: use dimensions <= 2048")
    if args.naive and max(m, n, k) > 256:
        raise ValueError("naive SIMT is deliberately limited to <=256")

    torch.cuda.set_per_process_memory_fraction(0.05)
    torch.manual_seed(17)
    a = torch.randn((m, k), device="cuda", dtype=torch.float32)
    b = torch.randn((k, n), device="cuda", dtype=torch.float32)
    reference = a @ b
    records = []
    artifacts = Path(args.artifact_dir)

    variants = [("simt_shared", cute_gemm.simt_shared), ("simt_register_tiled", cute_gemm.simt_register_tiled)]
    if args.naive:
        variants.insert(0, ("simt_naive", cute_gemm.simt_naive))
    for name, kernel in variants:
        c = torch.empty((m, n), device="cuda", dtype=torch.float32)
        compiled, wrapped = compile_variant(kernel, a, b, c, artifacts / f"{name}_{m}x{n}x{k}" / "compile")

        def run():
            # CuTe's default launch stream is the legacy stream. Passing the
            # current PyTorch stream explicitly is essential: otherwise CUDA
            # Graph captures an empty graph and reports launch noise.
            stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
            compiled(*wrapped, stream)
            return c

        run()
        torch.cuda.synchronize()
        torch.testing.assert_close(c, reference, rtol=2e-4, atol=2e-4)
        timing = bench(run, warmup=3, trials=7, calls=8)
        record = {"variant": name, "shape": [m, n, k], "dtype": "fp32", **timing}
        record["tflops"] = 2 * m * n * k / (record["median_us"] * 1e6)
        record["assembly"] = save_cute_assembly(compiled, artifacts / f"{name}_{m}x{n}x{k}")
        records.append(record)
        print(json.dumps(record, indent=2))

    # Honest Tensor Core reference: cuBLASLt/PyTorch dispatch, not a CuTe DSL kernel.
    ah, bh = a.to(torch.float16), b.to(torch.float16)
    out = cute_gemm.tensorcore_fp16(ah, bh)
    torch.testing.assert_close(out.float(), reference, rtol=2e-2, atol=2e-2)
    tc = bench(lambda: cute_gemm.tensorcore_fp16(ah, bh), warmup=3, trials=7, calls=8)
    tc_record = {"variant": "torch_cublaslt_tensorcore_reference", "shape": [m, n, k],
                 "dtype": "fp16 inputs; library accumulation semantics", **tc,
                 "tflops": 2 * m * n * k / (tc["median_us"] * 1e6),
                 "assembly": "not exported: vendor library dispatch"}
    records.append(tc_record)
    report = {"gpu_snapshot": gpu_snapshot(), "records": records,
              "notes": ["Shared GPU: timings are contention-qualified, not peak claims.",
                        "This report covers only the authored FP32 SIMT ladder; vendor/ contains separate TMA+WGMMA evidence."]}
    artifacts.mkdir(parents=True, exist_ok=True)
    (artifacts / f"results_{m}x{n}x{k}.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
