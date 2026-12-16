"""Изолированные проверки num_stages, warp specialization и CTA order на H100."""

from pathlib import Path
import json, sys
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))
from h100_tools import bench, dump_compiled, gpu_snapshot
from triton_gemm import TritonGemm


def study():
    torch.cuda.set_per_process_memory_fraction(0.05)
    torch._inductor.config.compile_threads = 1
    torch.manual_seed(2026)
    root = HERE / '.artifacts/pipeline_details'
    root.mkdir(parents=True, exist_ok=True)
    rows = []
    snapshots = [gpu_snapshot()]
    # WS off/on при ОДИНАКОВЫХ входах, shape, dtype, остальных параметрах.
    for size in (128, 512, 1024):
        a = torch.randn(size, size, device='cuda', dtype=torch.float16) * 0.1
        b = torch.randn_like(a) * 0.1
        reference = a.float() @ b.float()
        for ws in (False, True):
            runner = TritonGemm(mode='tma', stages=3, group_m=8, warp_specialize=ws)
            result = runner(a, b)
            torch.testing.assert_close(result, reference, rtol=2e-3, atol=5e-5)
            stats = bench(lambda: runner(a, b), trials=5, calls=4)
            metadata = dump_compiled(runner.last, root / f'ws_{ws}_N{size}')
            row = {'variant': f'tma_ws_{ws}', 'shape': (size, size, size), **stats, **metadata}
            rows.append(row)
            print(row, flush=True)
    # Порядок запуска конфигураций меняем в повторах: уменьшаем confound drift.
    a = torch.randn(2048, 1024, device='cuda', dtype=torch.float16) * 0.1
    b = torch.randn(1024, 2048, device='cuda', dtype=torch.float16) * 0.1
    runners = {g: TritonGemm(bm=64, bn=128, bk=64, stages=3, group_m=g) for g in (1, 4, 8)}
    for g, r in runners.items():
        torch.testing.assert_close(r(a, b), a.float() @ b.float(), rtol=2e-3, atol=5e-5)
    for repeat, order in enumerate([(1, 4, 8), (8, 4, 1), (4, 1, 8)]):
        for g in order:
            r = runners[g]
            stats = bench(lambda: r(a, b), trials=5, calls=4)
            rows.append(
                {
                    'variant': f'cta_group_{g}',
                    'group_m': g,
                    'repeat': repeat,
                    'shape': (2048, 2048, 1024),
                    **stats,
                }
            )
    snapshots.append(gpu_snapshot())
    (root / 'results.json').write_text(
        json.dumps({'records': rows, 'snapshots': snapshots}, indent=2)
    )
    return rows


def plot(rows):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(14, 4), layout='constrained')
    for ws in (False, True):
        selected = [r for r in rows if r['variant'] == f'tma_ws_{ws}']
        axes[0].plot(
            [r['shape'][0] for r in selected],
            [r['median_us'] for r in selected],
            marker='o',
            label=f'WS={ws}',
        )
    axes[0].set_ylabel('us')
    axes[0].set_xlabel('M=N=K')
    axes[0].legend()
    axes[0].set_title('TMA + WGMMA, matched config')
    for g in (1, 4, 8):
        selected = [r for r in rows if r['variant'] == f'cta_group_{g}']
        axes[1].plot(
            [r['repeat'] for r in selected],
            [r['median_us'] for r in selected],
            marker='o',
            label=f'group_M={g}',
        )
    axes[1].set_ylabel('us')
    axes[1].set_xlabel('Interleaved repetition')
    axes[1].legend()
    axes[1].set_title('CTA order: shared busy GPU, warm-cache')
    plt.show()
