# DSL benches

Compares GPU kernels written with `torch`, `torch.compile`, Triton, CuTe DSL, TileLang, CUDA C++ and ThunderKittens.

## Setup

The locked environment targets Linux x86-64 with Python 3.12 and an NVIDIA GPU.
Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and use an NVIDIA driver compatible with
the CUDA 13.0 stack in [uv.lock](uv.lock). CUDA C++ and ThunderKittens builds
require the CUDA 13.0 Toolkit and a supported host C++ compiler. ThunderKittens
uses C++20. Assembly export uses tools from the toolkit.

Run these commands from the repository root. Set `CUDA_HOME` in `.env` to
your toolkit directory and change `CUDA_VISIBLE_DEVICES` to the GPU you want to use.
Inside the notebook, the selected GPU appears as `cuda:0`.

```bash
uv sync --frozen
cp .env.example .env
```

```bash
CUDA_VISIBLE_DEVICES=0 uv run --frozen jupyter lab
```

`uv` can download Python 3.12 automatically. Launching with `uv run` puts the
environment's `ninja` on PATH for extension builds. Open notebooks from their
benchmark directories in JupyterLab so their relative source paths resolve.
Use `MAX_JOBS=1` when launching Jupyter if extension builds strain host memory.

To check the toolkit used by PyTorch, run this from the repository root.

```bash
uv run --frozen python -c 'import common, torch; from torch.utils.cpp_extension import CUDA_HOME; print("PyTorch CUDA", torch.version.cuda, "CUDA_HOME", CUDA_HOME)'
```

### CUDA MPS

If CUDA initialization reports `cudaErrorMpsConnectionFailed` (error 805), check
whether the host's NVIDIA MPS daemon is accessible to your user. If the host
allows direct CUDA access and MPS is optional, start Jupyter with a private,
empty MPS pipe directory.

```bash
CUDA_MPS_PIPE_DIRECTORY="$(mktemp -d)" CUDA_VISIBLE_DEVICES=0 uv run --frozen jupyter lab
```

Start a fresh notebook kernel from that server. If the host requires MPS, ask
the host administrator for the correct pipe directory.

### ThunderKittens

ThunderKittens is a header-only C++ library pinned as a Git submodule. Initialize
it from the repository root before running the ThunderKittens notebooks or tuner.

```bash
git submodule update --init --recursive third_party/ThunderKittens
```

Run the command again after pulling a change to the pinned revision.
`THUNDERKITTENS_ROOT` in `.env` optionally points to another checkout.
PyTorch builds the CUDA extension on its first call and caches it. The
ThunderKittens launchers select architecture flags for compute capability 8.x,
9.0, 10.0, 10.3, 10.7 and 12.0.

## Benchmarks

| Benchmark | Notebooks |
| --- | --- |
| [Vector add](01-vector-add/) | [Babanovil](01-vector-add/babanovil/bench.ipynb), [Dkuznedelev](01-vector-add/dkuznedelev/bench.ipynb), [Fvelikon](01-vector-add/fvelikon/bench.ipynb), [ThunderKittens](01-vector-add/sinfillo/bench.ipynb) |
| [RMSNorm](02-rmsnorm/) | [Babanovil](02-rmsnorm/babanovil/bench.ipynb), [Dkuznedelev](02-rmsnorm/dkuznedelev/bench.ipynb), [Fvelikon](02-rmsnorm/fvelikon/bench.ipynb), [M4xig1](02-rmsnorm/m4xig1/bench.ipynb), [ThunderKittens](02-rmsnorm/sinfillo/bench.ipynb) |
| [Chunked CE directory](03-chunked-ce/) | [Unfinished residual RMSNorm exercise](03-chunked-ce/babanovil/bench.ipynb). The reference and custom kernels still need implementation. |
| [Softmax](04-softmax/) | [Babanovil](04-softmax/babanovil/bench.ipynb), [Dkuznedelev](04-softmax/dkuznedelev/bench.ipynb) |
| [Transpose](05-transpose/) | [Babanovil](05-transpose/babanovil/bench.ipynb), [Dkuznedelev](05-transpose/dkuznedelev/bench.ipynb), [M4xig1](05-transpose/m4xig1/bench.ipynb) |
| [Matmul](06-matmul/) | [Babanovil](06-matmul/babanovil/bench.ipynb), [Dkuznedelev](06-matmul/dkuznedelev/bench.ipynb) |

Where a notebook defines `ENABLED_BACKENDS`, that list controls the default run.
The Babanovil RMSNorm and softmax notebooks leave some custom kernels disabled,
and both matmul notebooks leave CuTe disabled while its kernel is unfinished.

Copy [the benchmark template](templates/bench.ipynb) to
`<NN-kernel>/<username>/bench.ipynb` and keep your kernel sources next to it.
The shared runner, input, and assembly helpers live in [common/](common/).
[restricted_demo/](restricted_demo/) contains a small CUDA and PTX example of
how `__restrict__` affects generated code.

### Command-line checks and profiling

Run these commands from the repository root. Transpose profiling also requires
Nsight Compute (`ncu`) on PATH.

```bash
uv run --frozen python 06-matmul/dkuznedelev/test_tilelang_matmul.py
uv run --frozen python 02-rmsnorm/sinfillo/tuning/sweep.py --output /tmp/rmsnorm-sweep.json
05-transpose/dkuznedelev/profile_bank_conflicts.sh triton 4096 4096
```

## Running a kernel

`make_runner` gives every backend the same call. This example uses the imports
and local kernel modules in the [vector-add notebook](01-vector-add/dkuznedelev/bench.ipynb).

```python
import torch
import triton

import cute_vector_add
import tilelang_vector_add
import triton_vector_add
from common.inputs import make_inputs
from common.run import make_runner, run_benchmark

impls = {
    "torch": make_runner("torch", torch.add),
    "torch_compile": make_runner("torch_compile", lambda x, y: x + y),
    "triton": make_runner(
        "triton",
        triton_vector_add.vector_add_kernel(autotune=False),
        extra_args=lambda a, b, out: (a.numel(),),
        grid=lambda meta: (triton.cdiv(meta["n"], meta["BLOCK_SIZE"]),),
    ),
    "cute": make_runner("cute", cute_vector_add.add(autotune=False)),
    "tilelang": make_runner(
        "tilelang", tilelang_vector_add.add_,
        specialize=lambda kernel, a, b: kernel(a.numel()), name="vector_add",
    ),
    "cuda": make_runner("cuda", "cuda_vector_add.cu", entry="add"),
}

N = 1 << 24
inputs = make_inputs((N,), (N,))
output = impls["triton"](*inputs)
results = run_benchmark(impls, inputs, reference=torch.add, flops=N)
```

To benchmark several shapes, pass an input factory and a FLOP count function.
Each receives one shape tuple. The harness creates the inputs for that shape,
checks every implementation against the reference, and times it.

```python
results = run_benchmark(
    impls,
    inputs=lambda shape: make_inputs(shape, shape),
    reference=torch.add,
    flops=lambda shape: shape[0],
    shapes=[(1 << 20,), (1 << 22,), (1 << 24,)],
)
results[(1 << 24,)]["triton"]["median_us"]
```

Triton, CuTe and TileLang runners pass inputs followed by an output tensor.
By default the output is allocated like the first input. Triton and TileLang
accept `allocate_output(*inputs)` for a different output shape or layout.
CuTe accepts `prepare(*inputs)`, which returns the output tensor and a tuple
of extra launch arguments.

For TileLang, `specialize(kernel, *inputs)` receives the JIT factory and runtime
inputs and returns a specialized JIT kernel. You can also pass a callable that
already maps runtime inputs to a JIT kernel. `name` sets the assembly filenames.

`run_benchmark` validates against the supplied reference before timing each
implementation. It accepts `rtol` and `atol`, plus `validation_overrides` mapping
individual implementations to `(reference, rtol, atol)` tuples. The
`baseline` defaults to `torch_compile` and must identify an enabled runner.

Timing uses `torch.profiler` with CUDA/CUPTI support and clears L2 before each
measured run. Each sample sums GPU kernel durations for the invocation and
excludes cache clearing, CPU dispatch (including Dynamo), idle gaps, memcpy,
and memset activities. Concurrent kernels count separately. Run in isolation
from other profilers and unrelated CUDA work in the process. A repetition with
no recorded kernels raises an error.

`warmup` and `rep` are iteration counts. Results include median, p20 and p80
kernel time in microseconds, TFLOP/s, and effective GB/s. Effective bandwidth
uses the total size of the input and output tensors divided by median time.

## PTX and SASS

Call a runner at least once before exporting its assembly.

```python
from common.asm import dump_asm

impls["triton"].asm()                      # {name: {"ptx": ..., "sass": ...}}
dump_asm(impls["triton"].asm(), "asm/triton")
```

The eager `torch` runner returns an empty assembly mapping. Export uses
`nvdisasm` from `CUDA_HOME/bin`. CUDA extensions also use `cuobjdump` from
that directory. TileLang export uses `nvcc` to recompile its generated CUDA
source with the kernel's target and flags. The exported assembly may differ
from the binary used at launch.

Keep PTX and SASS listings with the corresponding benchmark. Generated TileLang
CUDA listings under `cuda/tilelang/` can be recreated by the export cells.
Clear notebook outputs before committing so the notebooks contain the code
and instructions for reproducing the results.

## Autotuning

Triton uses `triton.autotune` and CuTe uses Quack's `autotune`. Declare the
configuration choices and give tunable parameters defaults in the kernel signature.

```python
import cutlass
import cutlass.cute as cute
from quack.autotuner import AutotuneConfig

from common.run import autotunable


@autotunable(configs=[AutotuneConfig(threads_per_block=t) for t in (64, 128, 256, 512, 1024)])
@cute.jit
def add(a, b, out, threads_per_block: cutlass.Constexpr = 256): ...

add(autotune=True)    # picks the fastest config for each input shape
add(autotune=False)   # use signature and framework defaults
```

For Triton, use `triton.Config(...)` configs and pass `key=[...]`. The CuTe
runner expects a launcher selected with `@autotunable`, including for fixed
configurations.

## Benchmark sizes

Choose shapes that cover both launch-bound and throughput-bound cases for the
operation and GPU under test. For the FP32 vector-add example on a B300,
`N = 1 << 20` is dominated by fixed launch costs. Include `N = 1 << 24` to
compare throughput at a larger size.
