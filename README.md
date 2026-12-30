# DSL benches

Compares GPU kernels written with `torch`, `torch.compile`, Triton, CuTe DSL, TileLang and CUDA C++.

## Setup

```bash
uv sync --frozen
cp .env.example .env   # set CUDA_HOME for your machine
CUDA_VISIBLE_DEVICES=<free gpu> uv run --frozen jupyter lab
```

Start Jupyter with `uv run`: the CUDA build needs `ninja` from `.venv/bin` on PATH.

`uv sync --frozen` installs the Python dependencies recorded in `uv.lock`.
The environment uses Python 3.12, which uv can download automatically.

If CUDA initialization reports `cudaErrorMpsConnectionFailed` (error 805), check
whether the host's NVIDIA MPS daemon is accessible to your user. On a GPU that
allows direct CUDA access, and only if the host does not require MPS, launch
Jupyter with a private, empty MPS pipe directory so it does not use the shared daemon:

```bash
CUDA_MPS_PIPE_DIRECTORY="$(mktemp -d)" CUDA_VISIBLE_DEVICES=<free gpu> uv run --frozen jupyter lab
```

Start a fresh notebook kernel from that server; changing the environment after
CUDA initialization fails does not repair the running kernel. If your host
requires MPS, ask the host administrator for the correct pipe directory instead.

### ThunderKittens

ThunderKittens is pinned as a Git submodule at `third_party/ThunderKittens`.
It is a header-only C++ library, so its revision is pinned by Git rather than
`uv.lock`. Before running a ThunderKittens notebook, download its headers,
including `include/kittens.cuh`, from the repository root:

```bash
git submodule update --init --recursive third_party/ThunderKittens
```

Run this command again after pulling a change to the pinned revision.
Other frameworks only need the regular `uv sync --frozen` setup.

The default path works for every clone. `THUNDERKITTENS_ROOT` in `.env` provides
an optional override for development against another checkout.

For the versions in `uv.lock`, use a CUDA 13.0 Toolkit and a compatible NVIDIA
driver. Set `CUDA_HOME` in `.env` to the toolkit directory. The C++ compiler must
support C++20 and be supported by that toolkit. The CUDA toolkit provides
`nvcc`, `cuobjdump` and `nvdisasm`. You can inspect the selected versions with

```bash
uv run --frozen python -c 'import common, torch; from torch.utils.cpp_extension import CUDA_HOME; print("PyTorch CUDA", torch.version.cuda, "CUDA_HOME", CUDA_HOME)'
# Use the CUDA_HOME path printed above.
/usr/local/cuda-13.0/bin/nvcc --version
```

Open `01-vector-add/sinfillo/bench.ipynb` to run the example. The extension is
compiled on its first call for the selected GPU and cached by PyTorch. Building
requires the toolkit and headers on each machine. Use `MAX_JOBS=1` when launching
Jupyter on a machine with limited RAM. The notebook supports Ampere, Hopper and
the Blackwell/Rubin targets exposed by the pinned ThunderKittens version.

## Layout

```
common/                 shared harness
<NN-kernel>/<username>/ your kernels and bench.ipynb
```

Keep your work in your own subdirectory. `01-vector-add/fvelikon/` is a full example to copy.

## Running a kernel

`make_runner` gives every backend the same call:

```python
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

Triton, CuTe and TileLang kernels receive `(*inputs, out)`. `out` is allocated like the first input. For TileLang, `specialize` receives the JIT factory and runtime inputs and returns the specialized JIT kernel; `name` controls the exported filenames.

## PTX and SASS

Call a runner at least once, then:

```python
from common.asm import dump_asm

impls["triton"].asm()                      # {name: {"ptx": ..., "sass": ...}}
dump_asm(impls["triton"].asm(), "asm/triton")
```

`torch` returns `{}`, because eager ops have no per-kernel code. TileLang assembly is generated by recompiling its generated CUDA source with the kernel's target and compile flags; it may differ from the binary used at launch. Export requires NVCC and nvdisasm.

## Autotuning

Triton uses `triton.autotune` and CuTe uses Quack's `autotune`. Declare the options on the kernel, and give tunable parameters a default in its signature:

```python
@autotunable(configs=[AutotuneConfig(threads_per_block=t) for t in (64, 128, 256, 512, 1024)])
@cute.jit
def add(a, b, out, threads_per_block: cutlass.Constexpr = 256): ...

add(autotune=True)    # picks the fastest config for each input shape
add(autotune=False)   # no autotuner: signature and framework defaults
```

For Triton, use `triton.Config(...)` configs and pass `key=[...]`. CuTe kernels must use `@autotunable`, even if you never tune them.

## Benchmark timing

`run_benchmark` reports **GPU kernel time**, not end-to-end latency. After warmup, it clears L2 before each repetition and uses `torch.profiler` (CUDA/CUPTI required) to match kernel executions to launches inside the invocation. Each sample sums kernel durations, excluding cache clearing, CPU dispatch (including Dynamo), idle gaps, memcpy and memset activities. Concurrent kernels count separately. Run in isolation, without another profiler or unrelated CUDA work in the process. A repetition with no recorded kernels raises an error.

Use a large enough `N` to measure sustained throughput. For vector addition on a B300, try `N = 1 << 24`.
