"""H100 vector-add: scalar/vector widths and non-divisible tails."""
import json
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "06-matmul" / "n_logvi")]
from common.run import make_runner
from h100_tools import CuTeRunner, bench, dump_runner, gpu_snapshot, plot_rows
import triton_vector_add
from vector_add_experiments import memory_instructions, tail_info

SIZES = [1_048_576, 1_048_579, 16_777_216]


def implementations():
    impls = {"torch_eager": lambda a, b: a + b, "torch_compile": torch.compile(lambda a, b: a + b)}
    for width in (1, 2, 4):
        cuda_add = make_runner("cuda", HERE / "cuda_vector_add.cu", entry="add")
        def cuda_launch(a, b, width=width, cuda_add=cuda_add):
            return cuda_add(a, b, 256, width)
        cuda_launch.asm = cuda_add.asm
        impls[f"cuda_w{width}"] = cuda_launch
        impls[f"cute_w{width}"] = CuTeRunner(
            __import__("cute_vector_add").add(autotune=False), threads_per_block=256, width=width)
    impls["triton"] = make_runner("triton", triton_vector_add.vector_add_kernel(autotune=False),
                                  grid=lambda meta: (triton_vector_add.triton.cdiv(meta["n"], meta["BLOCK_SIZE"]),),
                                  extra_args=lambda a, b, out: (a.numel(),), BLOCK_SIZE=256)
    return impls


def run():
    torch.cuda.set_per_process_memory_fraction(0.05); torch.manual_seed(20261216)
    impls, records, failures = implementations(), [], {}
    for n in [1, 3, 255, 257, 1025, *SIZES]:
        a, b = torch.randn(n, device="cuda"), torch.randn(n, device="cuda")
        for name, fn in impls.items():
            try: torch.testing.assert_close(fn(a, b), a + b)
            except Exception as exc: failures[f"correctness:{name}:{n}"] = repr(exc)
        if n not in SIZES: continue
        for name, fn in impls.items():
            if any(k.startswith(f"correctness:{name}:") for k in failures): continue
            try:
                row = {"variant": name, "shape": [n], **bench(lambda: fn(a, b))}
                row.update(tail_info(n, int(name[-1]) if name.startswith(("cuda_w", "cute_w")) else 1, 256))
                row["effective_GB_s"] = 3 * n * 4 / row["median_us"] / 1e3; records.append(row)
            except Exception as exc: failures[f"bench:{name}:{n}"] = repr(exc)
    out = HERE / ".artifacts" / "h100_vector_add"; out.mkdir(parents=True, exist_ok=True)
    x, y = torch.randn(SIZES[-1], device="cuda"), torch.randn(SIZES[-1], device="cuda")
    asm_features = {}
    for name, fn in impls.items():
        if not hasattr(fn, "asm"): continue
        try: fn(x, y); torch.cuda.synchronize(); asm_features[name] = dump_runner(fn, out / "asm" / name)
        except Exception as exc: failures[f"asm:{name}"] = repr(exc)
    payload = {"gpu_snapshot": gpu_snapshot(), "records": records, "failures": failures,
               "asm_static": asm_features, "note": "warm-cache CUDA Graph; shared GPU"}
    (out / "results.json").write_text(json.dumps(payload, indent=2))
    if records: plot_rows(records, title="Vector add H100").savefig(out / "performance.png", dpi=150)
    print(json.dumps(payload, indent=2)); return payload


if __name__ == "__main__": run()
