"""H100 comparison of ordinary and online row-wise softmax."""
import json
import sys
from pathlib import Path
import torch
import triton

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "06-matmul" / "n_logvi")]
from common.run import make_runner
from h100_tools import CuTeRunner, bench, dump_runner, gpu_snapshot, plot_rows
import triton_softmax, cute_softmax

WIDE_SHAPES = [(1024, 1024), (256, 4096), (257, 4099)]
ONLINE_SHAPES = [(128, 4096), (32, 100_003)]


def _triton_wide(x):
    block = triton.next_power_of_2(x.shape[1])
    runner = make_runner("triton", triton_softmax.softmax_wide_kernel,
                         grid=lambda meta: (meta["rows"],),
                         extra_args=lambda x, out: (x.shape[0], x.shape[1]),
                         BLOCK_SIZE=block, num_warps=4 if block <= 2048 else 8)
    runner(x)
    return runner


def implementations(shape, online):
    cuda = make_runner("cuda", HERE / "cuda_softmax.cu", entry="softmax_online" if online else "softmax_wide")
    if online:
        triton_runner = make_runner("triton", triton_softmax.softmax_online_kernel,
            grid=lambda meta: (meta["rows"],), extra_args=lambda x, out: (x.shape[0], x.shape[1]),
            BLOCK_SIZE=1024, num_warps=4)
        cute = CuTeRunner(cute_softmax.softmax_online(autotune=False), threads_per_block=256)
    else:
        triton_runner = _triton_wide(torch.randn(shape, device="cuda"))
        cute = CuTeRunner(cute_softmax.softmax_wide(autotune=False), threads_per_block=256)
    return {"torch_eager": lambda x: torch.softmax(x, -1),
            "torch_compile": torch.compile(lambda x: torch.softmax(x, -1)),
            "cuda_online" if online else "cuda_wide": cuda,
            "triton_online" if online else "triton_wide": triton_runner,
            "cute_online" if online else "cute_wide": cute}


def run():
    torch.cuda.set_per_process_memory_fraction(0.05); torch.manual_seed(20261216)
    records, failures, asm = [], {}, {}
    for online, shapes in ((False, WIDE_SHAPES), (True, ONLINE_SHAPES)):
        for shape in shapes:
            x = torch.randn(shape, device="cuda") * 6
            ref = torch.softmax(x, -1)
            impls = implementations(shape, online)
            for name, fn in impls.items():
                try: torch.testing.assert_close(fn(x), ref, rtol=1e-5, atol=1e-6)
                except Exception as exc: failures[f"correctness:{name}:{shape}"] = repr(exc)
            for name, fn in impls.items():
                if any(k.startswith(f"correctness:{name}:") for k in failures): continue
                try:
                    row = {"variant": name, "shape": shape, "algorithm": "online" if online else "ordinary", **bench(lambda: fn(x))}
                    row["effective_GB_s"] = 2 * x.numel() * 4 / row["median_us"] / 1e3; records.append(row)
                except Exception as exc: failures[f"bench:{name}:{shape}"] = repr(exc)
            out = HERE / ".artifacts" / "h100_softmax" / "asm" / ("online" if online else "wide") / f"{shape[0]}x{shape[1]}"
            for name, fn in impls.items():
                if not hasattr(fn, "asm"): continue
                try: fn(x); torch.cuda.synchronize(); asm[f"{name}:{shape}"] = dump_runner(fn, out / name)
                except Exception as exc: failures[f"asm:{name}:{shape}"] = repr(exc)
    out = HERE / ".artifacts" / "h100_softmax"; out.mkdir(parents=True, exist_ok=True)
    payload = {"gpu_snapshot": gpu_snapshot(), "records": records, "failures": failures, "asm_static": asm,
               "note": "finite FP32 inputs; warm-cache CUDA Graph; shared GPU"}
    (out / "results.json").write_text(json.dumps(payload, indent=2))
    if records: plot_rows(records, title="Softmax H100").savefig(out / "performance.png", dpi=150)
    print(json.dumps(payload, indent=2)); return payload


if __name__ == "__main__": run()
