"""Runners и проверки для transpose; используй из bench.ipynb."""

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

SHAPES = [(512, 512), (2048, 2048), (4093, 2053)]
CHECK_SHAPES = [(0, 7), (7, 0), (1, 1), (3, 5), (31, 33), (33, 31), (65, 97)]
TILE_SIDE = 32
THREADS_PER_BLOCK = 256


def reference(x):
    # .T без .contiguous() — только view и не выполняет физический transpose.
    return x.T.contiguous()


def _module(stem):
    name = f"_n_logvi_transpose_{stem}"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, HERE / f"{stem}.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


def _checked(runner, *, cute_backend=False):
    def call(x):
        if not x.is_cuda or x.dtype != torch.float32 or x.ndim != 2 or not x.is_contiguous():
            raise ValueError("Нужен contiguous CUDA FP32 tensor формы (M, N)")
        if x.numel() >= 2**31:
            raise ValueError("Эти примеры ограничены numel < 2**31")
        if x.numel() == 0:
            return x.new_empty((x.shape[1], x.shape[0]))
        with torch.cuda.device(x.device):
            # Общий CuTe adapter не передаёт stream аргумент в JIT wrapper.
            # Не позволяем ему молча работать в другой очереди.
            if cute_backend:
                if torch.cuda.current_stream() != torch.cuda.default_stream():
                    raise ValueError("Эти CuTe-примеры запускаются только в default stream")
                if x.data_ptr() % 16:
                    raise ValueError("CuTe adapter требует выравнивание входа на 16 байт")
            # common выделяет storage формы входа: kernel пишет туда flat transpose,
            # а этот view задаёт правильную логическую форму без дополнительной копии.
            return runner(x).view(x.shape[1], x.shape[0])

    call.asm = runner.asm
    return call


def build_implementations(backends=("torch", "torch_compile", "cuda", "triton", "cute")):
    """Создаёт lazy runners; компиляция начинается при первом запуске."""
    impls = {}
    for backend in backends:
        if backend in ("torch", "torch_compile"):
            impls[backend] = _checked(make_runner(backend, reference))
        elif backend == "cuda":
            for variant in ("naive", "shared", "swizzled"):
                impls[f"cuda_{variant}"] = _checked(make_runner(
                    "cuda", HERE / "cuda_transpose.cu", entry=f"transpose_{variant}"))
        elif backend == "triton":
            kernels = _module("triton_transpose")
            extra = lambda x, out: (x.shape[0], x.shape[1])
            impls["triton_naive"] = _checked(make_runner(
                "triton", kernels.transpose_naive_kernel,
                grid=lambda meta: (triton.cdiv(meta["rows"] * meta["cols"], meta["BLOCK_SIZE"]),),
                extra_args=extra, BLOCK_SIZE=THREADS_PER_BLOCK, num_warps=4))
            impls["triton_tiled"] = _checked(make_runner(
                "triton", kernels.transpose_tiled_kernel,
                grid=lambda meta: (triton.cdiv(meta["rows"], meta["TILE"]),
                                   triton.cdiv(meta["cols"], meta["TILE"])),
                extra_args=extra, TILE=TILE_SIDE, num_warps=4))
            for label, swizzled in (("plain", False), ("swizzled", True)):
                impls[f"triton_shared_{label}_gluon"] = _checked(make_runner(
                    "triton", kernels.transpose_shared_kernel,
                    grid=lambda meta: (triton.cdiv(meta["rows"], meta["TILE"]),
                                       triton.cdiv(meta["cols"], meta["TILE"])),
                    extra_args=extra, TILE=TILE_SIDE, SWIZZLED=swizzled, num_warps=4))
        elif backend == "cute":
            kernels = _module("cute_transpose")
            for variant in ("naive", "shared", "swizzled"):
                impls[f"cute_{variant}"] = _checked(make_runner(
                    "cute", getattr(kernels, f"transpose_{variant}")(autotune=False)),
                    cute_backend=True)
        else:
            raise ValueError(f"Неизвестный backend: {backend}")
    return impls


@torch.no_grad()
def check_implementations(impls, device="cuda"):
    for shape in CHECK_SHAPES:
        (x,) = make_inputs(shape, device=device)
        expected = reference(x)
        for name, run in impls.items():
            # Проверка compiled baseline остаётся в run_benchmark: много малых
            # форм здесь иначе исчерпают torch.compile recompile limit.
            if name == "torch_compile":
                continue
            actual = run(x)
            assert actual.shape == expected.shape and actual.is_contiguous(), name
            torch.testing.assert_close(actual, expected, rtol=0, atol=0, msg=f"{name}: {shape}")
    torch.cuda.synchronize(device)
    print("Transpose: correctness OK, включая прямоугольные матрицы и хвосты")


def export_asm(impls, shape=(512, 512), device="cuda", directory=None):
    (x,) = make_inputs(shape, device=device)
    directory = Path(directory) if directory is not None else HERE / "asm"
    for name, run in impls.items():
        run(x)  # .asm() у JIT runners относится к последнему запуску.
        torch.cuda.synchronize(device)
        dump_asm(run.asm(), directory / name)
    print(f"PTX/SASS: {directory}; выбранная форма: {shape}")
