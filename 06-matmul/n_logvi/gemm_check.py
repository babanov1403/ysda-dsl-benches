"""Проверки CUDA/Triton GEMM; запускаются notebook-ом до замеров."""

from pathlib import Path
import sys
import torch
from torch.utils.cpp_extension import load

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
from triton_gemm import TritonGemm


def load_cuda():
    return load(
        name='nlogvi_cuda_gemm_h100',
        sources=[str(HERE / 'cuda_gemm.cu')],
        extra_cuda_cflags=['-O3', '-lineinfo', '-gencode=arch=compute_90a,code=sm_90a'],
        extra_ldflags=['-lcuda'],
    )


def check():
    torch.cuda.set_per_process_memory_fraction(0.05)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(42)
    module = load_cuda()
    for variant in range(10):
        dtype = torch.float32 if variant < 7 else torch.float16
        shapes = [(64, 64, 32), (128, 96, 64)]
        if variant not in (6, 8, 9):
            shapes.append((33, 65, 37))
        for m, n, k in shapes:
            a = torch.randn(m, k, device='cuda', dtype=dtype) * 0.1
            b = torch.randn(k, n, device='cuda', dtype=dtype) * 0.1
            print('CUDA check', variant, (m, n, k), flush=True)
            actual = module.gemm(a, b, variant)
            torch.cuda.current_stream().synchronize()
            torch.testing.assert_close(actual, a.float() @ b.float(), rtol=1e-3, atol=2e-5)
        print('CUDA variant', variant, 'PASS', flush=True)
    for mode in ('naive', 'dot', 'tma'):
        for stages in [1] if mode == 'naive' else [1, 2, 3]:
            a = torch.randn(128, 64, device='cuda', dtype=torch.float16) * 0.1
            b = torch.randn(64, 128, device='cuda', dtype=torch.float16) * 0.1
            runner = TritonGemm(mode=mode, stages=stages)
            print('Triton check', mode, stages, flush=True)
            out = runner(a, b)
            torch.cuda.current_stream().synchronize()
            torch.testing.assert_close(out, a.float() @ b.float(), rtol=1e-3, atol=2e-5)
            print(
                'Triton',
                mode,
                stages,
                'PASS;regs/shared=',
                runner.last.n_regs,
                runner.last.metadata.shared,
                flush=True,
            )
    print('ALL BASIC GEMM CHECKS PASS', flush=True)


if __name__ == '__main__':
    check()
