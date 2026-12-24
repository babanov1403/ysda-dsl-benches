"""Run the matched direct-GEMM unroll control on one H100.

Preparation validates every backend, output poison/canaries and graph replay.
Benchmark mode additionally performs paired CUDA-event and graph-replay timing.
``--allow-contended`` is deliberately explicit and labels all samples
``contended_diagnostic``; it is not an isolated performance result.
"""

from __future__ import annotations

import argparse
import contextlib
import fcntl
import hashlib
import importlib.metadata
import json
import os
import subprocess
import sys
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
NLOGVI = HERE.parent
ROOT = NLOGVI.parents[1]
for path in (ROOT, NLOGVI):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from controlled.assembly import source_hashes
from controlled.measure import (
    Protocol,
    capture,
    idle_preflight,
    interleaved,
    paired_ratio,
    summarize,
    telemetry,
)

CHECK_SHAPES = ((1, 1, 1), (127, 129, 131), (128, 128, 128), (512, 512, 512), (1024, 1024, 1024))
ASSEMBLY_SHAPES = ((127, 129, 131), (128, 128, 128))
BACKENDS = ('cuda', 'cute', 'gluon')
UNROLLS = (1, 4, 16)
LOCK = Path('/tmp/nlogvi-h100-experiments.lock')


def parse_shape(text):
    try:
        value = tuple(int(x) for x in text.lower().split('x'))
    except ValueError as exc:
        raise argparse.ArgumentTypeError('expected MxNxK') from exc
    if len(value) != 3 or min(value) < 1 or max(value) >= 2**31:
        raise argparse.ArgumentTypeError('expected positive Int32-safe MxNxK')
    return value


def args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=('prepare', 'benchmark'), default='prepare')
    parser.add_argument('--physical-gpu', type=int, default=0)
    parser.add_argument('--memory-fraction', type=float, default=0.025)
    parser.add_argument('--allow-contended', action='store_true')
    parser.add_argument('--rounds', type=int, default=12)
    parser.add_argument('--trials', type=int, default=3)
    parser.add_argument(
        '--timing-methods',
        nargs='+',
        choices=('cuda_events', 'cuda_graph'),
        default=('cuda_events', 'cuda_graph'),
    )
    parser.add_argument('--shapes', nargs='+', type=parse_shape, default=CHECK_SHAPES)
    parser.add_argument('--run-id')
    value = parser.parse_args(argv)
    if (
        value.physical_gpu < 0
        or not 0 < value.memory_fraction <= 1
        or value.rounds < 1
        or value.trials < 1
    ):
        parser.error('invalid GPU, memory fraction or timing count')
    if value.run_id is not None and (
        not value.run_id or value.run_id in ('.', '..') or Path(value.run_id).name != value.run_id
    ):
        parser.error('run-id must be a nonempty filename, without directories')
    return value


@contextlib.contextmanager
def flock():
    with LOCK.open('w') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        yield


def atomic_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False))
    temporary.replace(path)


def inputs(torch, shape, seed):
    m, n, k = shape
    generator = torch.Generator(device='cuda').manual_seed(seed)
    a = torch.randn((m, k), device='cuda', dtype=torch.float32, generator=generator) * 0.25
    b = torch.randn((k, n), device='cuda', dtype=torch.float32, generator=generator) * 0.25
    guard = 32
    storage = torch.full((m * n + 2 * guard,), 12345.0, device='cuda', dtype=torch.float32)
    out = storage[guard : guard + m * n].view(m, n)
    return a, b, out, storage, guard


def verify(torch, call, a, b, out, storage, guard, reference):
    out.fill_(float('nan'))
    a_before, b_before = a.clone(), b.clone()
    call()
    torch.cuda.current_stream().synchronize()
    torch.testing.assert_close(out.cpu(), reference, rtol=2e-4, atol=2e-4)
    torch.testing.assert_close(a, a_before, rtol=0, atol=0)
    torch.testing.assert_close(b, b_before, rtol=0, atol=0)
    if not bool((storage[:guard] == 12345.0).all() and (storage[-guard:] == 12345.0).all()):
        raise AssertionError('output canary changed')
    return reference


def provenance_hashes():
    dependencies = (NLOGVI / 'controlled' / 'measure.py', NLOGVI / 'controlled' / 'assembly.py')
    return {
        str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in dependencies
    }


def verify_replay(torch, call, out, reference, storage, guard):
    out.fill_(float('nan'))
    call()
    torch.cuda.current_stream().synchronize()
    torch.testing.assert_close(out.cpu(), reference, rtol=2e-4, atol=2e-4)
    if not bool((storage[:guard] == 12345.0).all() and (storage[-guard:] == 12345.0).all()):
        raise AssertionError('output canary changed during replay')


def run(value):
    # This is intentionally before importing torch: the physical GPU becomes
    # visible as cuda:0, while NVML telemetry still receives the physical id.
    os.environ['CUDA_VISIBLE_DEVICES'] = str(value.physical_gpu)
    os.environ.setdefault('MAX_JOBS', '1')
    os.environ.setdefault('TORCH_CUDA_ARCH_LIST', '9.0a')
    import torch
    import triton

    from direct_unroll.kernels import Bound

    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError('require exactly one visible CUDA device')
    if torch.cuda.get_device_capability()[0] != 9:
        raise RuntimeError('this control is configured for SM90/H100')
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(value.memory_fraction)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision('highest')
    protocol = Protocol(rounds=value.rounds, trials_per_round=value.trials)
    run_id = value.run_id or datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')
    artifacts = NLOGVI / '.artifacts' / 'direct_unroll' / run_id
    output = (
        (HERE / 'results' / f'benchmark_{run_id}.json')
        if value.mode == 'benchmark'
        else artifacts / 'prepare.json'
    )
    if output.exists():
        raise FileExistsError(f'run already exists: {output}')
    preflight = idle_preflight(value.physical_gpu, protocol, value.allow_contended)
    payload = {
        'schema_version': 1,
        'run_id': run_id,
        'mode': value.mode,
        'status': 'running',
        'allow_contended': value.allow_contended,
        'classification_policy': 'contended_diagnostic'
        if value.allow_contended
        else 'strict_quiet',
        'source_sha256': source_hashes(HERE),
        'controlled_dependency_sha256': provenance_hashes(),
        'git_revision': subprocess.check_output(
            ['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True
        ).strip(),
        'device_physical': value.physical_gpu,
        'device_name': torch.cuda.get_device_name(),
        'compute_capability': list(torch.cuda.get_device_capability()),
        'cuda_visible_devices': os.environ['CUDA_VISIBLE_DEVICES'],
        'memory_fraction': value.memory_fraction,
        'torch': torch.__version__,
        'triton': triton.__version__,
        'cutlass_dsl': importlib.metadata.version('nvidia-cutlass-dsl'),
        'cuda_runtime_build': torch.version.cuda,
        'protocol': asdict(protocol),
        'shapes': [list(shape) for shape in value.shapes],
        'backends': list(BACKENDS),
        'unrolls': list(UNROLLS),
        'timing_methods': list(value.timing_methods),
        'preflight': preflight,
        'telemetry_initial': telemetry(value.physical_gpu),
        'correctness': [],
        'assembly': [],
        'measurements': [],
    }
    atomic_json(output, payload)
    for shape_index, shape in enumerate(value.shapes):
        a, b, out, storage, guard = inputs(torch, shape, protocol.seed + shape_index)
        # The nine implementations share A/B and mathematical order; create
        # the CPU FP64 reference once per shape, outside all timed work.
        reference = (a.cpu().double() @ b.cpu().double()).float()
        prepared = {}
        for backend in BACKENDS:
            for unroll in UNROLLS:
                artifact = (
                    artifacts / 'kernels' / ('x'.join(map(str, shape))) / f'{backend}_u{unroll}'
                )
                bound = Bound(backend, unroll, a, b, out, artifact)
                verify(torch, bound, a, b, out, storage, guard, reference)
                graph, capture_info = capture(bound, protocol, expected_kernel_calls=1)
                verify_replay(torch, graph.replay, out, reference, storage, guard)
                key = bound.name
                prepared[key] = (bound, graph)
                payload['correctness'].append(
                    {
                        'shape': list(shape),
                        'implementation': key,
                        'status': 'passed',
                        'reference': 'CPU FP64 matmul rounded to FP32',
                        'graph_replay': 'passed',
                        'capture': capture_info,
                    }
                )
                if shape in ASSEMBLY_SHAPES:
                    payload['assembly'].append(
                        {
                            'shape': list(shape),
                            'implementation': key,
                            'artifact_path': str(artifact.relative_to(ROOT)),
                            'resources': bound.assembly(),
                        }
                    )
                print('prepared', shape, key, flush=True)
        if value.mode == 'benchmark':
            for timing_method in value.timing_methods:
                targets = {
                    key: graph if timing_method == 'cuda_graph' else bound
                    for key, (bound, graph) in prepared.items()
                }
                observations, snapshots = interleaved(
                    targets,
                    protocol,
                    value.physical_gpu,
                    timing_method=timing_method,
                    allow_contended=value.allow_contended,
                )
                complete = len(snapshots) == 2 * protocol.rounds and all(
                    {item['round'] for item in observations if item['implementation'] == key}
                    == set(range(protocol.rounds))
                    for key in targets
                )
                quiet = all(item['idle_resident_check']['eligible'] for item in snapshots)
                classification = (
                    'contended_diagnostic'
                    if value.allow_contended or not quiet
                    else 'unoccupied_quiet_window'
                )
                if complete:
                    for summary in summarize(observations):
                        payload['measurements'].append(
                            {
                                'shape': list(shape),
                                'implementation': summary['implementation'],
                                'backend': summary['implementation'].rsplit('_u', 1)[0],
                                'requested_unroll': int(
                                    summary['implementation'].rsplit('_u', 1)[1]
                                ),
                                'timing_method': timing_method,
                                'classification': classification,
                                'validity': 'diagnostic'
                                if classification == 'contended_diagnostic'
                                else 'eligible',
                                'complete_block': True,
                                'quiet_block': quiet,
                                'summary': summary,
                            }
                        )
                payload.setdefault('blocks', []).append(
                    {
                        'shape': list(shape),
                        'timing_method': timing_method,
                        'complete_block': complete,
                        'quiet_block': quiet,
                        'observations': observations,
                        'snapshots': snapshots,
                        'paired_ratios': {
                            key: paired_ratio(observations, 'cuda_u1', key)
                            for key in targets
                            if key != 'cuda_u1'
                        }
                        if complete
                        else {},
                    }
                )
        atomic_json(output, payload)
    payload['status'] = 'prepared' if value.mode == 'prepare' else 'completed'
    payload['telemetry_final'] = telemetry(value.physical_gpu)
    atomic_json(output, payload)


def main(argv=None):
    value = args(argv)
    value.run_id = value.run_id or datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')
    try:
        with flock():
            run(value)
    except Exception as exc:
        # ``run`` writes its initial payload before any JIT work.  Preserve a
        # concrete terminal failure rather than leaving a crashed run marked
        # ``running``.  A preflight failure has no payload yet and is re-raised.
        output = (
            HERE / 'results' / f'benchmark_{value.run_id}.json'
            if value.mode == 'benchmark'
            else NLOGVI / '.artifacts' / 'direct_unroll' / value.run_id / 'prepare.json'
        )
        if output.exists():
            try:
                payload = json.loads(output.read_text())
                payload['status'] = 'failed'
                payload['failure'] = {'type': type(exc).__name__, 'message': str(exc)}
                atomic_json(output, payload)
            except (OSError, json.JSONDecodeError):
                # Never replace the original JIT/compiler error with a failure
                # to record diagnostics.
                output = None
        raise


if __name__ == '__main__':
    main()
