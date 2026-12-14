"""Runners и проверки для softmax; используй из bench.ipynb."""

import importlib.util
import sys
from pathlib import Path

import torch
import triton

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.asm import dump_asm
from common.inputs import make_inputs
from common.run import make_runner

SHAPES = [(4096, 256), (1024, 1024), (256, 4096)]
ONLINE_SHAPES = [(1, 100_003), (128, 100_003)]
CHECK_SHAPES = [(0, 7), (7, 0), (1, 1), (3, 31), (3, 33), (3, 257), (2, 1025)]
ONLINE_CHUNK = 1024
MAX_TRITON_WIDE = 32768


def reference(x):
    return torch.softmax(x, dim=-1)


def _module(stem):
    name = f"_n_logvi_softmax_{stem}"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, HERE / f"{stem}.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


def _checked(runner, *, cute_backend=False):
    def call(x):
        if not x.is_cuda or x.dtype != torch.float32 or x.ndim != 2 or not x.is_contiguous():
            raise ValueError("Нужен contiguous CUDA FP32 tensor формы (rows, cols)")
        if x.numel() >= 2**31:
            raise ValueError("Эти примеры ограничены numel < 2**31")
        if x.numel() == 0:
            return torch.empty_like(x)
        with torch.cuda.device(x.device):
            if cute_backend:
                if torch.cuda.current_stream() != torch.cuda.default_stream():
                    raise ValueError("Эти CuTe-примеры запускаются только в default stream")
                if x.data_ptr() % 16:
                    raise ValueError("CuTe adapter требует выравнивание входа на 16 байт")
            return runner(x)

    call.asm = runner.asm
    return call


def _triton_wide(kernel):
    # BLOCK_SIZE — constexpr, зависит от ширины строки, а не от общего numel.
    # Кэшируем runner с нужной compile-time конфигурацией для каждой ширины.
    cache = {}
    last = None

    def call(x):
        nonlocal last
        width = x.shape[1]
        if width > MAX_TRITON_WIDE:
            raise ValueError("Для cols > 32768 выбери online-only набор реализаций")
        if width not in cache:
            block = triton.next_power_of_2(width)
            cache[width] = make_runner(
                "triton", kernel, grid=lambda meta: (meta["rows"],),
                extra_args=lambda x, out: (x.shape[0], x.shape[1]),
                BLOCK_SIZE=block, num_warps=4 if block <= 2048 else 8)
        last = cache[width]
        return last(x)

    def asm():
        if last is None:
            raise RuntimeError("Перед .asm() сначала вызови runner(x)")
        return last.asm()

    call.asm = asm
    return call


def build_implementations(backends=("torch", "torch_compile", "cuda", "triton", "cute"), *, online_only=False):
    """Finite-input FP32 softmax; configs фиксированы, autotune выключен."""
    impls = {}
    variants = ("online",) if online_only else ("wide", "online")
    for backend in backends:
        if backend in ("torch", "torch_compile"):
            impls[backend] = _checked(make_runner(backend, reference))
        elif backend == "cuda":
            for variant in variants:
                impls[f"cuda_{variant}"] = _checked(make_runner(
                    "cuda", HERE / "cuda_softmax.cu", entry=f"softmax_{variant}"))
        elif backend == "triton":
            kernels = _module("triton_softmax")
            if not online_only:
                impls["triton_wide"] = _checked(_triton_wide(kernels.softmax_wide_kernel))
            impls["triton_online"] = _checked(make_runner(
                "triton", kernels.softmax_online_kernel, grid=lambda meta: (meta["rows"],),
                extra_args=lambda x, out: (x.shape[0], x.shape[1]),
                BLOCK_SIZE=ONLINE_CHUNK, num_warps=4))
        elif backend == "cute":
            kernels = _module("cute_softmax")
            for variant in variants:
                impls[f"cute_{variant}"] = _checked(make_runner(
                    "cute", getattr(kernels, f"softmax_{variant}")(autotune=False)),
                    cute_backend=True)
        else:
            raise ValueError(f"Неизвестный backend: {backend}")
    return impls


@torch.no_grad()
def check_implementations(impls, device="cuda", *, long_rows=False):
    cases = [make_inputs(shape, device=device)[0] for shape in CHECK_SHAPES]
    # Проверяем устойчивость: большие logits, одинаковые logits, сдвиг строки.
    cases += [torch.full((3, 257), 10000.0, device=device),
              torch.linspace(-10000, 10000, 257, device=device).repeat(3, 1),
              make_inputs((3, 257), device=device)[0] + 1000.0]
    if long_rows:
        cases.append(make_inputs((2, 100_003), device=device)[0])
    for x in cases:
        expected = reference(x)
        for name, run in impls.items():
            if name == "torch_compile":
                continue  # baseline проверяется на benchmark shapes, без recompile storm.
            actual = run(x)
            assert actual.shape == x.shape and actual.is_contiguous(), name
            torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6,
                                       msg=f"{name}: {tuple(x.shape)}")
            if x.shape[1]:
                torch.testing.assert_close(actual.sum(-1), torch.ones(x.shape[0], device=device),
                                           rtol=1e-5, atol=1e-6, msg=name)
    torch.cuda.synchronize(device)
    print("Softmax: correctness OK, включая хвосты и большие конечные logits")


def export_asm(impls, shape=(256, 1024), device="cuda", directory=None):
    (x,) = make_inputs(shape, device=device)
    directory = Path(directory) if directory is not None else HERE / "asm"
    for name, run in impls.items():
        run(x)
        torch.cuda.synchronize(device)
        dump_asm(run.asm(), directory / name)
    print(f"PTX/SASS: {directory}; выбранная форма: {shape}")
