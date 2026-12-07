"""BF16 transpose runners and a single-launch entry point for Nsight Compute."""

import argparse
import sys
from pathlib import Path

import torch
import triton

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from common.inputs import make_inputs
from common.run import _do_bench, make_runner
from tilelang_transpose import specialize, tilelang_transpose_
from triton_transpose import transpose_kernel

DEVICE = torch.device("cuda")
DTYPE = torch.bfloat16
TILE = 32
TILELANG_BLOCK_SIZES = (16, 32, 64, 128)


def transpose_reference(x):
    return x.transpose(0, 1).contiguous()


def allocate_transpose(x):
    return x.new_empty((x.shape[1], x.shape[0]))


def make_transpose_runner(kernel):
    return make_runner(
        "triton",
        kernel,
        allocate_output=allocate_transpose,
        extra_args=lambda x, out: (*x.shape, *x.stride()),
        grid=lambda meta: (
            triton.cdiv(meta["rows"], meta["TILE"]),
            triton.cdiv(meta["cols"], meta["TILE"]),
        ),
        TILE=TILE,
    )


def available_tilelang_block_sizes(x):
    shared_limit = torch.cuda.get_device_properties(x.device).shared_memory_per_block_optin
    # The kernel uses two square shared-memory tiles.
    return tuple(size for size in TILELANG_BLOCK_SIZES if 2 * size**2 * x.element_size() <= shared_limit)


def make_tilelang_runner():
    """Tune once per (device, dtype, shape)."""
    cache = {}

    def select_kernel(kernel, x):
        if x.ndim != 2 or not x.is_contiguous():
            raise ValueError("TileLang transpose requires a contiguous 2D input")
        key = (x.device, x.dtype, tuple(x.shape))
        if key not in cache:
            with torch.cuda.device(x.device):
                candidates = [
                    (size, specialize(kernel, x, size)) for size in available_tilelang_block_sizes(x)
                ]
                out = allocate_transpose(x)

                def median_ms(candidate):
                    _, compiled = candidate
                    return _do_bench(lambda: compiled(x, out), return_mode="median")

                # Match the sweep's cold-cache timing; compilation and tuning
                # happen on the runner's first call, before steady-state timing.
                cache[key] = min(candidates, key=median_ms)
        return cache[key][1]

    run = make_runner(
        "tilelang", tilelang_transpose_, specialize=select_kernel,
        allocate_output=allocate_transpose, name="transpose_kernel",
    )
    run.block_sizes = lambda: {key: size for key, (size, _) in cache.items()}
    return run


implementations = {
    "torch": make_runner("torch", transpose_reference),
    "triton": make_transpose_runner(transpose_kernel),
    "tilelang": make_tilelang_runner(),
}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=(*implementations, "torch_compile"))
    parser.add_argument("rows", type=int)
    parser.add_argument("cols", type=int)
    args = parser.parse_args()
    inputs = make_inputs((args.rows, args.cols), dtype=DTYPE, device=DEVICE)
    if args.backend == "torch_compile":
        run = make_runner("torch_compile", transpose_reference)
    else:
        run = implementations[args.backend]
    with torch.inference_mode():
        run(*inputs)
        torch.cuda.synchronize()
        with torch.cuda.profiler.profile():
            run(*inputs)
            torch.cuda.synchronize()
