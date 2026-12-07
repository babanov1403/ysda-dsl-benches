"""BF16 transpose runners and a single-launch entry point for Nsight Compute."""

import argparse
import sys
from pathlib import Path

import torch
import triton

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from common.inputs import make_inputs
from common.run import make_runner
from tilelang_transpose import specialize, tilelang_transpose_
from triton_transpose import transpose_kernel

DEVICE = torch.device("cuda")
DTYPE = torch.bfloat16
TILE = 32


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


implementations = {
    "torch": make_runner("torch", transpose_reference),
    "triton": make_transpose_runner(transpose_kernel),
    "tilelang": make_runner(
        "tilelang",
        tilelang_transpose_,
        specialize=lambda kernel, x: specialize(kernel, x, TILE),
        allocate_output=allocate_transpose,
        name="transpose_kernel",
    ),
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
