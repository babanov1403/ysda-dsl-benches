"""Воспроизводимые CUDA/Triton GEMM эксперименты, вызываемые из notebook."""

from pathlib import Path
import json
import sys
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
from h100_tools import bench, gpu_snapshot, dump_compiled, features
from gemm_check import load_cuda, check
from triton_gemm import TritonGemm
from common.asm import so_asm, dump_asm

CUDA_NAMES = [
    'naive',
    'shared16',
    'register_tile',
    'cp_async_wait',
    'cp_async_pipeline',
    'cp_async_pipeline_swizzle',
    'tma_scalar',
    'wmma_shared',
    'tma_wgmma_pipeline',
    'tma_wgmma_specialized',
]


def study():
    torch.cuda.set_per_process_memory_fraction(0.05)
    torch._inductor.config.compile_threads = 1
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(2026)
    outdir = HERE / '.artifacts/gemm'
    outdir.mkdir(parents=True, exist_ok=True)
    snapshot = gpu_snapshot()
    print('GPU snapshot:', snapshot, flush=True)
    check()
    module = load_cuda()
    cuda_asm = so_asm(module.__file__)
    dump_asm({'all_cuda_gemm': cuda_asm}, outdir / 'asm/cuda')
    rows = []
    errors = []

    def checkpoint():
        (outdir / 'results.json').write_text(
            json.dumps(
                {
                    'snapshot': snapshot,
                    'records': rows,
                    'errors': errors,
                    'precision': 'FP32 SIMT separately from FP16->FP32 Tensor Core',
                    'method': 'short warm-cache CUDA Graph, shared busy GPU',
                },
                indent=2,
                default=str,
            )
        )

    def one(name, fn, a, b, metadata=None):
        shape = (a.shape[0], b.shape[1], a.shape[1])
        y = fn()
        torch.testing.assert_close(y, a.float() @ b.float(), rtol=2e-3, atol=5e-5)
        stats = bench(fn, trials=5, calls=4)
        record = {
            'variant': name,
            'shape': shape,
            'dtype': str(a.dtype),
            **stats,
            'TFLOP/s': 2 * shape[0] * shape[1] * shape[2] / stats['median_us'] / 1e6,
        }
        if metadata:
            record.update(metadata())
        rows.append(record)
        checkpoint()
        print(name, shape, str(a.dtype), f"{stats['median_us']:.3f} us", flush=True)

    # SIMT и CUDA memory mechanisms сравниваем в FP32. Наивный ограничиваем512.
    for size in (128, 512, 1024):
        a = torch.randn(size, size, device='cuda') * 0.1
        b = torch.randn_like(a) * 0.1
        one('torch_fp32', lambda: a @ b, a, b)
        compiled = torch.compile(lambda a, b: a @ b)
        one('torch_compile_fp32', lambda: compiled(a, b), a, b)
        for variant in range(7):
            if variant == 0 and size > 512:
                continue
            one('cuda_' + CUDA_NAMES[variant], lambda v=variant: module.gemm(a, b, v), a, b)
        tri = TritonGemm(mode='dot', bm=32, bn=64, bk=32, stages=1, precision='ieee')
        one(
            'triton_dot_ieee',
            lambda: tri(a, b),
            a,
            b,
            lambda: {'resources': dump_compiled(tri.last, outdir / f'asm/triton_fp32_N{size}')},
        )
    # Tensor Core: вход FP16, FP32 accumulator И output во всех custom kernels.
    for size in (128, 512, 1024):
        a = torch.randn(size, size, device='cuda', dtype=torch.float16) * 0.1
        b = torch.randn_like(a) * 0.1
        # torch.mm возвращает FP16; .float() добавляет отдельное преобразование выхода.
        one('torch_fp16_cast_fp32', lambda: (a @ b).float(), a, b)
        compiled = torch.compile(lambda a, b: (a @ b).float())
        one('torch_compile_fp16_cast_fp32', lambda: compiled(a, b), a, b)
        for variant in (7, 8, 9):
            one('cuda_' + CUDA_NAMES[variant], lambda v=variant: module.gemm(a, b, v), a, b)
        # Bounded settings sweep: isolate one parameter at a time.
        configs = [
            ('s1_g1', 1, 1, 4, False),
            ('s2_g1', 2, 1, 4, False),
            ('s3_g1', 3, 1, 4, False),
            ('s3_g8', 3, 8, 4, False),
            ('s3_g8_w8', 3, 8, 8, False),
        ]
        for tag, stages, group, warps, ws in configs:
            tri = TritonGemm(stages=stages, group_m=group, warps=warps, warp_specialize=ws)
            one(
                'triton_dot_' + tag,
                lambda: tri(a, b),
                a,
                b,
                lambda t=tri, p=tag: {
                    'resources': dump_compiled(t.last, outdir / f'asm/triton_{p}_N{size}')
                },
            )
        for stages in (1, 2, 3):
            tri = TritonGemm(mode='tma', stages=stages, group_m=8)
            one(
                f'triton_tma_s{stages}',
                lambda: tri(a, b),
                a,
                b,
                lambda t=tri: {
                    'resources': dump_compiled(t.last, outdir / f'asm/triton_tma_s{stages}_N{size}')
                },
            )
    # Tail correctness: ordinary pointers; TMA row pitch restrictions documented.
    for m, n, k in ((33, 65, 37), (127, 129, 67)):
        a = torch.randn(m, k, device='cuda', dtype=torch.float16) * 0.1
        b = torch.randn(k, n, device='cuda', dtype=torch.float16) * 0.1
        tri = TritonGemm(stages=3)
        one('triton_dot_tail', lambda: tri(a, b), a, b)
        one('cuda_wmma_tail', lambda: module.gemm(a, b, 7), a, b)
    # Проверяем поддержку WS: исключение сохраняем, без замены ложным результатом.
    for mode in ('dot', 'tma'):
        a = torch.randn(128, 64, device='cuda', dtype=torch.float16) * 0.1
        b = torch.randn(64, 128, device='cuda', dtype=torch.float16) * 0.1
        tri = TritonGemm(mode=mode, stages=3, warp_specialize=True)
        try:
            one(
                'triton_' + mode + '_warp_specialize',
                lambda: tri(a, b),
                a,
                b,
                lambda t=tri, p=mode: {
                    'resources': dump_compiled(t.last, outdir / f'asm/triton_{p}_ws')
                },
            )
        except Exception as exc:
            errors.append({'variant': mode + '_warp_specialize', 'error': str(exc)[:1800]})
            print('WS unsupported/failed:', mode, str(exc)[:300], flush=True)
            checkpoint()
    # Один и тот же объем работы с разным CTA order, более крупная матрица.
    a = torch.randn(2048, 1024, device='cuda', dtype=torch.float16) * 0.1
    b = torch.randn(1024, 2048, device='cuda', dtype=torch.float16) * 0.1
    for group in (1, 4, 8):
        tri = TritonGemm(bm=64, bn=128, bk=64, stages=3, group_m=group)
        one(
            f'triton_L2_group{group}',
            lambda: tri(a, b),
            a,
            b,
            lambda t=tri, g=group: {
                'resources': dump_compiled(t.last, outdir / f'asm/triton_l2_g{g}')
            },
        )
    checkpoint()
    print('Saved:', outdir, flush=True)
    return rows, errors, snapshot


def plot(records):
    import matplotlib.pyplot as plt

    for dtype in ('torch.float32', 'torch.float16'):
        selected = [r for r in records if r['dtype'] == dtype and r['shape'][0] == 512]
        if not selected:
            continue
        fig, axes = plt.subplots(1, 2, figsize=(15, 5), layout='constrained')
        names = [r['variant'] for r in selected]
        axes[0].barh(names, [r['median_us'] for r in selected])
        axes[0].set_xlabel('us')
        axes[1].barh(names, [r['TFLOP/s'] for r in selected])
        axes[1].set_xlabel('TFLOP/s')
        fig.suptitle(dtype + ' GEMM512; warm-cache; shared busy H100')
        for ax in axes:
            ax.invert_yaxis()
            ax.grid(axis='x', alpha=0.2)
        plt.show()
    for size in (128, 512, 1024):
        selected = [
            r
            for r in records
            if r['dtype'] == 'torch.float16'
            and r['shape'] == (size, size, size)
            and (r['variant'].startswith('triton_dot_s') or r['variant'].startswith('triton_tma_'))
        ]
        if not selected:
            continue
        fig, ax = plt.subplots(figsize=(12, 4), layout='constrained')
        ax.bar([r['variant'] for r in selected], [r['median_us'] for r in selected])
        ax.tick_params(axis='x', rotation=40)
        ax.set_ylabel('us')
        ax.set_title(f'Triton stages / TMA / CTA order, N={size}')
        plt.show()
