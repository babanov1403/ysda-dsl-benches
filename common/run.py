import gc
import tempfile
from bisect import bisect_right
from functools import partial
from pathlib import Path

import torch
import triton
from triton import runtime
from triton.testing import _summarize_statistics

from common.asm import cubin_asm, so_asm

_compiled = {}  # hash -> CompiledKernel, in compile order
_triton_compile = triton.compile


_BENCH_RANGE = "common.run.iteration"


def _kernel_times_ms(events, rep):
    # Match by launch, not execution time: kernels can run after the CPU range ends.
    ranges = sorted((e.start_ns(), e.end_ns()) for e in events
                    if e.activity_type() == "user_annotation" and e.name() == _BENCH_RANGE)
    if len(ranges) != rep:
        raise RuntimeError(f"Expected {rep} benchmark ranges, found {len(ranges)}")
    starts = [start for start, _ in ranges]
    launches = {}
    for event in events:
        if event.activity_type() in ("cuda_runtime", "cuda_driver"):
            t = event.start_ns()
            i = bisect_right(starts, t) - 1
            if i >= 0 and t < ranges[i][1]:
                launches[event.correlation_id()] = i

    times = [0] * rep
    for event in events:
        if event.activity_type() == "kernel":
            i = launches.get(event.correlation_id())
            if i is not None:
                times[i] += event.duration_ns()
    if not all(times):
        raise RuntimeError("No CUDA kernel measured for a benchmark iteration. Check CUPTI support and kernel launches.")
    return [t / 1e6 for t in times]


def _do_bench(fn, warmup=25, rep=100, grad_to_none=None, quantiles=None, return_mode="mean"):
    """
    Sum CUDA kernel durations per invocation, excluding host dispatch and GPU idle time.

    Benchmark the runtime of the provided function. By default, returns the mean runtime of :code:`fn` as a single float.

    :param fn: Function to benchmark
    :type fn: Callable
    :param warmup: Warmup time (in COUNTS). Controls how long the function is run before timing begins.
    :type warmup: int
    :param rep: Repetition time (in COUNTS). Controls the total duration of the timed runs.
    :type rep: int
    :param grad_to_none: Reset the gradient of the provided tensors to None before each run,
        to avoid gradient accumulation affecting timing.
    :type grad_to_none: list[torch.Tensor], optional
    :param quantiles: If provided, return these quantiles of the runtime distribution instead
        of a summary statistic. For example, ``[0.2, 0.5, 0.8]`` returns the 20th, 50th, and
        80th percentile runtimes in ms. When set, ``return_mode`` is ignored.
    :type quantiles: list[float], optional
    :param return_mode: The summary statistic to return when ``quantiles`` is not set.
        ``"mean"`` and ``"median"`` return a single float. ``"min"`` and ``"max"`` return
        the fastest and slowest run respectively. ``"all"`` returns the raw list of
        per-run timings in ms. Default is ``"mean"``.
    :type return_mode: str
    :return: A single float by default, a list of floats if ``quantiles`` is provided,
        or a list of all per-run timings if ``return_mode="all"``.
    :rtype: float | list[float]
    """
    assert return_mode in ["min", "max", "mean", "median", "all"]

    di = runtime.driver.active.get_device_interface()

    fn()
    di.synchronize()

    cache = runtime.driver.active.get_empty_cache_for_benchmark()

    for _ in range(warmup):
        fn()
    di.synchronize()

    activities = [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
    with torch.profiler.profile(activities=activities) as trace:
        for _ in range(rep):
            if grad_to_none is not None:
                for x in grad_to_none:
                    x.grad = None
            runtime.driver.active.clear_cache(cache)
            with torch.profiler.record_function(_BENCH_RANGE):
                fn()
        di.synchronize()
    times = _kernel_times_ms(trace.profiler.kineto_results.events(), rep)
    return _summarize_statistics(times, quantiles, return_mode)




def _recording_compile(*args, **kwargs):
    # torch.compile's static launcher drops PTX/cubin, so keep them at compile time.
    kernel = _triton_compile(*args, **kwargs)
    _compiled[kernel.hash] = kernel
    return kernel


def _torch(kernel):
    return kernel, dict


def _torch_compile(kernel, *, options=None, dynamic=None):
    from torch._inductor.runtime.triton_heuristics import CachingAutotuner

    torch._inductor.config.force_disable_caches = True
    # Worker processes compile kernels out of reach of the triton.compile hook below.
    torch._inductor.config.compile_threads = 1
    triton.compile = _recording_compile
    tuners = lambda: [o for o in gc.get_objects() if type(o) is CachingAutotuner]
    known = {id(t) for t in tuners()}

    def asm():
        # Inductor may have cleared the compile results of unused autotuning candidates.
        winners = {
            t.compile_results[0].kernel.hash
            for t in tuners()
            if id(t) not in known and t.compile_results and hasattr(t.compile_results[0].kernel, "hash")
        }
        # Autotuning picks a new kernel per shape: the latest compile wins each name.
        selected = {k.name: k for h, k in _compiled.items() if h in winners}
        return {name: cubin_asm(kernel.asm) for name, kernel in selected.items()}

    return torch.compile(kernel, options=options, dynamic=dynamic), asm


def autotunable(configs, key=None):
    """Declares autotuning on a kernel: triton.autotune for triton.Config, Quack's autotune for AutotuneConfig.

    decorated(autotune=False) skips the autotuner entirely, so the kernel runs with its own defaults.
    """

    def decorate(jit_fn):
        def select(autotune=True):
            if isinstance(configs[0], triton.Config):
                return triton.autotune(configs, key)(jit_fn) if autotune else jit_fn
            return partial(_cute_runner, jit_fn, configs if autotune else None, key)

        return select

    return decorate


def _triton(kernel, grid, extra_args=lambda *tensors: (), *, allocate_output=None, **constants):
    last = None

    def call(*inputs):
        nonlocal last
        out = torch.empty_like(inputs[0]) if allocate_output is None else allocate_output(*inputs)
        last = kernel[grid](*inputs, out, *extra_args(*inputs, out), **constants)
        return out

    return call, lambda: {last.name: cubin_asm(last.asm)}


def _cute_bench(fn, quantiles):
    # Quack's default CUDA-graph benchmark captures nothing from a CuTe launch and reports 0 ms.
    return _do_bench(fn, warmup=5, rep=50, quantiles=list(quantiles))


def _cute_runner(kernel, configs, key, *, prepare=None):
    import cutlass.cute as cute
    from cutlass.base_dsl.compiler import DumpDir
    from cutlass.cute.runtime import from_dlpack
    from quack.autotuner import autotune

    cache = {}
    last = last_config = held = held_wrapped = None

    def call(*inputs, **config):
        nonlocal last, last_config, held, held_wrapped
        # A custom launcher can provide its output tensor and runtime arguments (e.g. a stream).
        out, extra = prepare(*inputs) if prepare is not None else (torch.empty_like(inputs[0]), ())
        # from_dlpack costs ~5 us per tensor, so reuse the wrappers while the inputs stay the same.
        if held is None or any(x is not y for x, y in zip(inputs, held)):
            held, held_wrapped = inputs, [from_dlpack(t, assumed_align=16 if prepare is None else None) for t in inputs]
        tensors = (*inputs, out)
        wrapped = [*held_wrapped, from_dlpack(out, assumed_align=16)]
        spec = (tuple((t.device, t.dtype, t.shape, t.stride()) for t in tensors), *config.items())
        if spec not in cache:
            # CuTe reads the dumped PTX and cubin into memory, so the files don't need to outlive compile.
            # Line info adds .loc directives for asm() without changing the generated instructions.
            with tempfile.TemporaryDirectory() as dump_dir:
                options = cute.KeepPTX, cute.KeepCUBIN, cute.GenerateLineInfo(True), DumpDir(dump_dir)
                cache[spec] = cute.compile[options](kernel, *wrapped, *extra, **config)
        last, last_config = cache[spec], config
        last(*wrapped, *extra)
        return out

    def asm():
        listing = cubin_asm({"ptx": last.__ptx__, "cubin": last.__cubin__})
        return {kernel.__name__: {**listing, "config": last_config}}

    if not configs:
        return call, asm
    return autotune(configs, key, do_bench=_cute_bench, cache_results=False)(call), asm


def _cute(selected, **options):
    return selected(**options)


def _tilelang(kernel, specialize=None, name="tilelang", *, allocate_output=None):
    # With no separate specializer, kernel itself maps inputs to a JITKernel.
    last = None

    def call(*inputs):
        nonlocal last
        out = torch.empty_like(inputs[0]) if allocate_output is None else allocate_output(*inputs)
        compiled = kernel(*inputs) if specialize is None else specialize(kernel, *inputs)
        compiled(*inputs, out)
        last = compiled
        return out

    def asm():
        if last is None:
            raise RuntimeError("Call the TileLang runner before exporting assembly")
        from tilelang.contrib import nvcc

        # TileLang's export helpers recompile generated CUDA with the kernel's
        # target and flags; this is not necessarily the binary used at launch.
        with last.target:
            options = nvcc.default_compile_options(last.compile_flags)
            source = last.get_kernel_source()
            ptx = nvcc.compile_cuda(source, target_format="ptx", options=options).decode("utf-8")
            cubin = nvcc.compile_cuda(source, target_format="cubin", options=options)
        return {name: cubin_asm({"ptx": ptx, "cubin": cubin})}

    return call, asm


def _cuda(source, entry, *, extra_include_paths=(), extra_cuda_cflags=()):
    from torch.utils.cpp_extension import load

    source = Path(source).resolve()
    module = None

    def call(*inputs):
        nonlocal module
        if module is None:
            module = load(
                name=source.stem,
                sources=[str(source)],
                extra_include_paths=list(extra_include_paths),
                extra_cuda_cflags=["-O3", "-lineinfo", *extra_cuda_cflags],
            )
        return getattr(module, entry)(*inputs)

    return call, lambda: {source.stem: so_asm(module.__file__)}


BACKENDS = {"torch": _torch, "torch_compile": _torch_compile, "triton": _triton, "cute": _cute, "cuda": _cuda,
            "tilelang": _tilelang}


def make_runner(backend, kernel, **options):
    """Returns fn(*inputs) -> output, with fn.asm() -> {name: {"ptx", "sass"}} after a call.

    Triton and TileLang accept an allocate_output(*inputs) callback for custom output shapes or layouts.
    """
    call, asm = BACKENDS[backend](kernel, **options)

    def runner(*inputs):
        return call(*inputs)

    runner.asm = asm
    return runner


@torch.no_grad()
def run_benchmark(impls, inputs, reference, flops, baseline="torch_compile", warmup=25, rep=100,
                  *, shapes=None, rtol=1e-5, atol=1e-6, validation_overrides=None):
    """Time one input tuple, or sweep shapes with inputs(shape) and flops(shape) callbacks.

    A sweep returns {shape: {implementation: metrics}} in the supplied order.
    validation_overrides maps implementation names to (reference, rtol, atol) tuples.
    """
    validation_overrides = {} if validation_overrides is None else validation_overrides
    if shapes is None:
        return _benchmark_inputs(impls, inputs, reference, flops, baseline, warmup, rep, rtol, atol,
                                 validation_overrides)

    results = {}
    for shape in shapes:
        if shape in results:
            raise ValueError(f"Duplicate benchmark shape: {shape}")
        print(f"Shape {shape}")
        results[shape] = _benchmark_inputs(impls, inputs(shape), reference, flops(shape), baseline, warmup, rep,
                                           rtol, atol, validation_overrides)
    return results


def _benchmark_inputs(impls, inputs, reference, flops, baseline, warmup, rep, rtol, atol, validation_overrides):
    default_expected = reference(*inputs) if any(name not in validation_overrides for name in impls) else None
    results = {}
    for name, fn in impls.items():
        if name in validation_overrides:
            ref, impl_rtol, impl_atol = validation_overrides[name]
            expected = ref(*inputs)
        else:
            expected, impl_rtol, impl_atol = default_expected, rtol, atol
        useful_bytes = sum(t.numel() * t.element_size() for t in (*inputs, expected))
        torch.testing.assert_close(fn(*inputs), expected, rtol=impl_rtol, atol=impl_atol,
                                   msg=lambda detail: f"{name}: {detail}")
        p20, median, p80 = _do_bench(lambda: fn(*inputs), warmup=warmup, rep=rep, quantiles=[0.2, 0.5, 0.8])
        seconds = median * 1e-3
        results[name] = {
            "median_us": median * 1e3,
            "p20_us": p20 * 1e3,
            "p80_us": p80 * 1e3,
            "TFLOP/s": flops / seconds / 1e12,
            "effective_GB/s": useful_bytes / seconds / 1e9,
        }
    for name, r in results.items():
        speedup = results[baseline]["median_us"] / r["median_us"]
        print(f"{name:>14}: {r['median_us']:.3f} us (p20-p80: {r['p20_us']:.3f}-{r['p80_us']:.3f}) | "
              f"{r['TFLOP/s']:.6f} TFLOP/s | {r['effective_GB/s']:.2f} GB/s | {speedup:.2f}x")
    return results


