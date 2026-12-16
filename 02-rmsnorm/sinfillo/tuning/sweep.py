"""Run with the repository environment: uv run --frozen python 02-rmsnorm/sinfillo/tuning/sweep.py."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
from statistics import median
import sys

import torch

BENCH_DIR = Path(__file__).resolve().parents[1]
ROOT = BENCH_DIR.parents[1]
BASELINE_DIR = BENCH_DIR.with_name("fvelikon")
sys.path[:0] = [str(path) for path in (ROOT, BENCH_DIR, BASELINE_DIR)
                if str(path) not in sys.path]
from common.inputs import make_inputs
from common.run import make_runner, run_benchmark
from tuning.tune_rmsnorm import TunedRMSNorm, configurations
import triton_rmsnorm


def build_runner():
    tk_root = Path(os.environ.get("THUNDERKITTENS_ROOT", ROOT / "third_party/ThunderKittens"))
    include = tk_root / "include"
    if not (include / "kittens.cuh").is_file():
        raise FileNotFoundError(
            "Run git submodule update --init --recursive third_party/ThunderKittens "
            "from the repository root, or set THUNDERKITTENS_ROOT"
        )
    major, minor = torch.cuda.get_device_capability()
    sm = 10 * major + minor
    if major == 8:
        macro, arch = "SM80", str(sm)
    elif sm in (90, 100, 103, 107, 120):
        macro, arch = f"SM{sm}", f"{sm}a"
    else:
        raise ValueError(f"Unsupported compute capability {major}.{minor}")
    return make_runner(
        "cuda", BENCH_DIR / "thunderkittens_rmsnorm.cu", entry="rmsnorm",
        extra_include_paths=[str(include)],
        extra_cuda_cflags=["-std=c++20", "--expt-extended-lambda", f"-DKITTENS_{macro}",
                          f"-gencode=arch=compute_{arch},code=sm_{arch}",
                          f"-gencode=arch=compute_{arch},code=compute_{arch}"],
    )


def reference(x, w):
    return torch.nn.functional.rms_norm(x, (x.shape[-1],), w, 1e-6)


@torch.no_grad()
def check_variants(base):
    # Every specialization is tested with tails, inactive warps, and full tiles.
    widths = [1, 7, 31, 32, 33, 255, 256, 257, 511, 512, 513, 1000,
              1023, 1024, 1025, 2047, 2048, 2049, 3072, 4095, 4096, 4097,
              8191, 8192, 8196, 16385, 32769, 65537, 131072]
    checks, max_abs = 0, 0.
    for n in widths:
        for m in (1, 5, 17):
            x, w = make_inputs((m, n), (n,))
            expected = reference(x, w)
            torch.testing.assert_close(base(x, w), expected, rtol=1e-5, atol=1e-6,
                                       msg=f"{m}x{n}: default")
            for config in configurations(n):
                result = base(x, w, *config)
                torch.testing.assert_close(result, expected, rtol=1e-5, atol=1e-6,
                                           msg=f"{m}x{n}: {config}")
                max_abs = max(max_abs, (result - expected).abs().max().item())
                checks += 1
    for config in configurations(257):
        x = torch.zeros(5, 257, device="cuda")
        w = torch.randn(257, device="cuda")
        torch.testing.assert_close(base(x, w, *config), x, rtol=0, atol=0)
        assert base(x[:0], w, *config).shape == (0, 257)
        with torch.cuda.stream(torch.cuda.Stream()):
            x, w = make_inputs((5, 257), (257,))
            torch.testing.assert_close(base(x, w, *config), reference(x, w), rtol=1e-5, atol=1e-6)
    # Host validation must reject unsupported/undersized configurations before launch.
    x, w = make_inputs((5, 1025), (1025,))
    for config in [("unknown", 1024, 4), ("stream", 1000, 4), ("stream", 1024, 3),
                   ("register", 1024, 4), ("cooperative", 256, 4)]:
        try:
            base(x, w, *config)
        except RuntimeError:
            pass
        else:
            raise AssertionError(f"Invalid configuration accepted: {config}")
    torch.cuda.synchronize()
    print(f"PASS {checks} random shape/config pairs, zeros, empty batches, custom streams; max_abs={max_abs}", flush=True)
    return {"random_checks": checks, "max_abs": max_abs}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=BENCH_DIR / "sweep-results.json")
    args = parser.parse_args()
    torch.manual_seed(42)
    base = build_runner()
    validation = check_variants(base)
    tuned = TunedRMSNorm(base)
    tk_triton = triton_rmsnorm.rmsnorm_kernel(autotune=True)
    impls = {
        "cuda": make_runner("cuda", BASELINE_DIR / "cuda_rmsnorm.cu", entry="rmsnorm"),
        "triton": make_runner("triton", tk_triton,
                              extra_args=lambda x, w, out: (x.stride(0), x.shape[1], 1e-6),
                              grid=lambda meta: (meta["x_ptr"].shape[0],)),
        "tk_default": base,
        "tk_tuned": tuned,
    }
    shapes = [(512, 1024), (4096, 3072), (4096, 4096)]
    searches = {}
    for shape in shapes:
        x, w = make_inputs(shape, (shape[1],))
        best = tuned.tune(x, w)
        searches[str(shape)] = {"best": best, "trials": tuned.trials[tuned.key(x, w)]}
    # Fresh inputs and independent measurements after choosing configurations.
    sweeps, triton_configs = [], {}
    for repeat in range(3):
        print(f"Validation benchmark {repeat + 1}/3", flush=True)
        order = dict(reversed(list(impls.items()))) if repeat % 2 else impls
        results = {}
        for shape in shapes:
            results[str(shape)] = run_benchmark(
                order, make_inputs(shape, (shape[1],)), reference,
                4 * shape[0] * shape[1], baseline="cuda",
            )
            triton_configs[str(shape)] = str(tk_triton.best_config)
        sweeps.append(results)
    summary = {
        str(shape): {name: median(s[str(shape)][name]["median_us"] for s in sweeps) for name in impls}
        for shape in shapes
    }
    report = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "gpu": torch.cuda.get_device_name(), "capability": torch.cuda.get_device_capability(),
        "torch": torch.__version__, "cuda": torch.version.cuda,
        "triton": __import__("triton").__version__,
        "validation": validation, "searches": searches, "triton_configs": triton_configs,
        "sweeps": sweeps, "summary_us": summary,
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
