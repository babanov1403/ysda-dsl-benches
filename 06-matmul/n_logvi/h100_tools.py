"""Общие helpers ночного исследования H100; лежат в личном каталоге автора."""

import json
import statistics
import subprocess
from pathlib import Path

import torch


def gpu_snapshot():
    fields = 'index,name,uuid,memory.used,utilization.gpu,clocks.sm,power.draw'
    result = subprocess.run(
        ['nvidia-smi', f'--query-gpu={fields}', '--format=csv,noheader'],
        capture_output=True,
        text=True,
        timeout=10,
    )
    return {
        'fields': fields,
        'gpus': result.stdout.strip().splitlines(),
        'note': 'Общая H100: чужая нагрузка может влиять на измерения.',
    }


def bench(fn, warmup=3, trials=7, calls=8):
    """Короткий warm-cache CUDA Graph benchmark, без Python overhead в replay.

    Сначала fn компилируется и прогревается. Graph содержит calls вызовов.
    Медиана event-времени replay / calls. Это не cold-L2 benchmark common.run.
    Не использовать для stateful функций с накапливающимися side effects.
    """
    with torch.no_grad():
        for _ in range(warmup):
            result = fn()
        torch.cuda.current_stream().synchronize()
        graph = torch.cuda.CUDAGraph(keep_graph=True)
        with torch.cuda.graph(graph):
            for _ in range(calls):
                result = fn()
        # Проверяем, что CuTe/другая библиотека действительно попала в graph.
        from cuda.bindings import driver as cuda

        status, nodes, count = cuda.cuGraphGetNodes(cuda.CUgraph(graph.raw_cuda_graph()), 0)
        if int(status) != 0 or count == 0:
            raise RuntimeError("CUDA Graph пуст: проверь явный stream у launcher")
        graph.instantiate()
        # Прогрев графа; capture не входит в измерение.
        graph.replay()
        torch.cuda.current_stream().synchronize()
        times = []
        for _ in range(trials):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            graph.replay()
            end.record()
            end.synchronize()
            times.append(start.elapsed_time(end) * 1000 / calls)
    ordered = sorted(times)
    return {
        'median_us': statistics.median(times),
        'p20_us': ordered[len(times) // 5],
        'p80_us': ordered[min(len(times) - 1, 4 * len(times) // 5)],
        'samples_us': times,
        'method': 'warm-cache CUDA graph replay',
        'calls_per_replay': calls,
        'trials': trials,
    }


def features(ptx):
    import re

    ptx = re.sub(r"//[^\n]*", "", ptx)
    return {
        name: ptx.count(token)
        for name, token in {
            'global_load': 'ld.global',
            'global_store': 'st.global',
            'shared_load': 'ld.shared',
            'shared_store': 'st.shared',
            'shuffle': 'shfl.sync',
            'barrier': 'bar.sync',
            'cp_async': 'cp.async.',
            'tma_load': 'cp.async.bulk.tensor',
            'mma': 'mma.sync',
            'wgmma': 'wgmma.mma_async',
            'xor': 'xor.b32',
            'lop3': 'lop3.b32',
            'vector2': '.v2.',
            'vector4': '.v4.',
            'local_load': 'ld.local',
            'local_store': 'st.local',
        }.items()
    }


def dump_compiled(compiled, directory):
    """Сохраняет compiler IR, PTX, SASS и ресурсы конкретной специализации Triton."""
    from common.asm import cubin_asm

    # warmup() только компилирует; драйверные register/spill атрибуты в Triton
    # 3.8 появляются при загрузке binary, до первого запуска они отсутствуют.
    if not hasattr(compiled, 'n_regs'):
        compiled._init_handles()
    path = Path(directory)
    path.mkdir(parents=True, exist_ok=True)
    for stage in ('ttir', 'ttgir', 'llir', 'ptx'):
        if stage in compiled.asm:
            (path / f'kernel.{stage}').write_text(compiled.asm[stage])
    listing = cubin_asm(compiled.asm)
    (path / 'kernel.sass').write_text(listing['sass'])
    metadata = {
        'n_regs': compiled.n_regs,
        'n_spills': compiled.n_spills,
        'shared': compiled.metadata.shared,
        'num_warps': compiled.metadata.num_warps,
        'ptx_features_static': features(compiled.asm['ptx']),
    }
    (path / 'resources.json').write_text(json.dumps(metadata, indent=2))
    return metadata


def dump_runner(run, directory):
    from common.asm import dump_asm

    listing = run.asm()
    dump_asm(listing, directory)
    return {name: features(value['ptx']) for name, value in listing.items()}


def plot_rows(records, key='median_us', title='H100 experiment'):
    import matplotlib.pyplot as plt

    labels = [str(r['variant']) + '\n' + str(r.get('shape', '')) for r in records]
    fig, ax = plt.subplots(figsize=(max(10, len(records) * 0.5), 4), layout='constrained')
    ax.bar(range(len(records)), [r[key] for r in records])
    ax.set_xticks(range(len(records)), labels, rotation=65, ha='right', fontsize=8)
    ax.set_ylabel(key)
    ax.set_title(title + ' (shared GPU; warm cache)')
    ax.grid(axis='y', alpha=0.2)
    return fig


class CuTeRunner:
    """CuTe launcher c ЯВНЫМ динамическим stream для корректного CUDA Graph.

    raw_jit должен принимать stream: cuda.CUstream и передавать .launch(stream=stream).
    selected = module.fn(autotune=False) (partial от common.autotunable).
    Конфигурация constexpr задаётся при создании runner, например threads_per_block=256.
    """

    def __init__(self, selected, **config):
        self.raw = selected.args[0] if hasattr(selected, 'args') else selected
        self.config = config
        self.cache = {}
        self.last = None

    def __call__(self, *inputs):
        import cutlass.cute as cute
        from cutlass.cute.runtime import from_dlpack
        from cutlass.base_dsl.compiler import DumpDir
        from cuda.bindings import driver as cuda
        import tempfile

        out = torch.empty_like(inputs[0])
        tensors = (*inputs, out)
        if any(t.numel() and t.data_ptr() % 16 for t in tensors):
            raise ValueError("CuTeRunner promises 16-byte aligned tensor bases")
        wrapped = [from_dlpack(t, assumed_align=16) for t in tensors]
        stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
        key = tuple((t.device, t.dtype, tuple(t.shape), tuple(t.stride())) for t in tensors)
        if key not in self.cache:
            with tempfile.TemporaryDirectory() as folder:
                self.cache[key] = cute.compile[
                    cute.KeepPTX, cute.KeepCUBIN, cute.GenerateLineInfo(True), DumpDir(folder)
                ](self.raw, *wrapped, stream=stream, **self.config)
        self.last = self.cache[key]
        self.last(*wrapped, stream)
        return out

    def asm(self):
        from common.asm import cubin_asm

        return {
            self.raw.__name__: cubin_asm({'ptx': self.last.__ptx__, 'cubin': self.last.__cubin__})
        }
