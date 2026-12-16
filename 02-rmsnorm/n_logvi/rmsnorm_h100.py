"""Короткий серийный H100 experiment для RMSNorm (запускать из bench.ipynb)."""
import json
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "06-matmul" / "n_logvi")]

from common.run import make_runner
from h100_tools import CuTeRunner, bench, dump_runner, gpu_snapshot, plot_rows
import triton_rmsnorm
import cute_rmsnorm

EPS = 1e-6
SHAPES = [(1024, 1024), (2048, 4096), (257, 8195)]


def reference(x, w):
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + EPS) * w


def implementations():
    return {
        "torch_eager": lambda x, w: reference(x, w),
        "torch_compile": torch.compile(reference),
        "cuda_full_row": make_runner("cuda", HERE / "cuda_rmsnorm.cu", entry="rmsnorm"),
        "triton_full_row": make_runner(
            "triton", triton_rmsnorm.rmsnorm_kernel(autotune=False),
            grid=lambda meta: (meta["x_ptr"].shape[0],),
            extra_args=lambda x, w, out: (x.shape[1], EPS), BLOCK_SIZE=1024, num_warps=4),
        # One CTA per row with a streaming loop, rather than a full-row
        # register tile (the latter is examined in rms_boundary.py).
        "cute_block_streaming": CuTeRunner(cute_rmsnorm.rmsnorm(autotune=False),
                                            threads_per_block=256, eps=EPS),
    }


def run():
    torch.cuda.set_per_process_memory_fraction(0.05)
    torch.manual_seed(20261216)
    impls, records, failures = implementations(), [], {}
    for shape in [(1, 1), (3, 257), (7, 1025), *SHAPES]:
        x, w = torch.randn(shape, device="cuda"), torch.randn(shape[1], device="cuda")
        expected = reference(x, w)
        for name, fn in impls.items():
            try:
                torch.testing.assert_close(fn(x, w), expected, rtol=1e-5, atol=1e-5)
            except Exception as exc:
                failures[f"correctness:{name}:{shape}"] = repr(exc)
    for shape in SHAPES:
        x, w = torch.randn(shape, device="cuda"), torch.randn(shape[1], device="cuda")
        for name, fn in impls.items():
            if any(key.startswith(f"correctness:{name}:") for key in failures):
                continue
            try:
                item = {"variant": name, "shape": shape, **bench(lambda: fn(x, w))}
                item["effective_GB_s"] = 3 * x.numel() * x.element_size() / item["median_us"] / 1e3
                records.append(item)
            except Exception as exc:
                failures[f"bench:{name}:{shape}"] = repr(exc)
    out = HERE / ".artifacts" / "h100_rmsnorm"
    out.mkdir(parents=True, exist_ok=True)
    for name, fn in impls.items():
        if not hasattr(fn, "asm"):
            continue
        try:
            x, w = torch.randn(SHAPES[1], device="cuda"), torch.randn(SHAPES[1][1], device="cuda")
            fn(x, w); torch.cuda.synchronize()
            dump_runner(fn, out / "asm" / name)
        except Exception as exc:
            failures[f"asm:{name}"] = repr(exc)
    payload = {"gpu_before_after": gpu_snapshot(), "records": records, "failures": failures,
               "note": "warm-cache CUDA Graph; shared GPU, results are contention-qualified"}
    (out / "results.json").write_text(json.dumps(payload, indent=2))
    if records:
        plot_rows(records, title="RMSNorm H100").savefig(out / "performance.png", dpi=150)
    print(json.dumps(payload, indent=2))
    return payload


if __name__ == "__main__":
    run()
