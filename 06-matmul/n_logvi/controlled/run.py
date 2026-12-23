"""Prepare controlled GEMMs or run a separately requested timing session.

The default is preparation only. A benchmark requires explicit --mode benchmark
and a quiet-GPU preflight; --allow-contended labels observations diagnostic.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PARENT = HERE.parent
for directory in (ROOT, PARENT):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

from controlled.assembly import source_hashes
from controlled.config import CONFIGS, SHAPES
from controlled.measure import (
    Protocol,
    capture,
    idle_preflight,
    interleaved,
    paired_ratio,
    summarize,
    telemetry,
    timestamp,
)

SMOKE_SHAPES = ((1, 1, 1), (3, 5, 7), (16, 16, 16), (17, 19, 23), (65, 67, 35), (19, 17, 0))


def shape_argument(text):
    try:
        shape = tuple(map(int, text.lower().split('x')))
    except ValueError as exc:
        raise argparse.ArgumentTypeError('Expected MxNxK') from exc
    if len(shape) != 3 or min(shape[:2]) < 1 or shape[2] < 0:
        raise argparse.ArgumentTypeError('Require positive M,N and nonnegative K')
    m, n, k = shape
    if max(m, n, k, m * k, k * n, m * n) > (1 << 31) - 1:
        raise argparse.ArgumentTypeError('Shape exceeds the Int32 indexing contract')
    return shape


def atomic_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(payload, indent=2, ensure_ascii=False))
    temp.replace(path)


def correctness(runner, a, b, out, storage, guard):
    import torch

    out.fill_(float('nan'))
    before_a = a.clone()
    before_b = b.clone()
    runner()
    torch.cuda.current_stream().synchronize()
    # FP64 reference on CPU for small correctness cases, outside timed work.
    ref = (before_a.cpu().double() @ before_b.cpu().double()).float()
    actual = out.cpu()
    torch.testing.assert_close(actual, ref, rtol=2e-4, atol=2e-4)
    torch.testing.assert_close(a, before_a, rtol=0, atol=0)
    torch.testing.assert_close(b, before_b, rtol=0, atol=0)
    assert bool((storage[:guard] == 12345.0).all())
    assert bool((storage[-guard:] == 12345.0).all())
    error = (actual - ref).abs()
    return {
        'status': 'passed',
        'max_abs_error': error.max().item() if error.numel() else 0.0,
        'reference': 'CPU FP64 matmul rounded to FP32',
        'rtol': 2e-4,
        'atol': 2e-4,
        'output_canaries_intact': True,
        'inputs_unchanged': True,
    }


def inputs(shape, seed, dtype_name="float32"):
    import torch

    m, n, k = shape
    gen = torch.Generator(device='cuda').manual_seed(seed)
    dtype = getattr(torch, dtype_name)
    a = (torch.randn((m, k), device='cuda', dtype=torch.float32, generator=gen) * 0.25).to(dtype)
    b = (torch.randn((k, n), device='cuda', dtype=torch.float32, generator=gen) * 0.25).to(dtype)
    guard = 32  # 128-byte aligned prefix; canaries are outside the output view.
    storage = torch.full((m * n + 2 * guard,), 12345.0, device='cuda')
    out = storage[guard : guard + m * n].view(m, n)
    return a, b, out, storage, guard


def run(args):
    configs = tuple(c for c in CONFIGS if c.stage in args.stages)

    def backends_for(cfg):
        return ('triton',) if cfg.family == 'automatic_layout' else args.backends

    expected = str(args.physical_gpu)
    visible = os.environ.get('CUDA_VISIBLE_DEVICES')
    if visible is None:
        os.environ['CUDA_VISIBLE_DEVICES'] = expected
    elif visible != expected:
        raise RuntimeError(f'Expected CUDA_VISIBLE_DEVICES={expected}, got {visible!r}')
    os.environ.setdefault('MAX_JOBS', '1')
    os.environ.setdefault('TORCH_CUDA_ARCH_LIST', '9.0a')
    protocol = Protocol(
        rounds=args.rounds,
        calls_per_graph=args.calls,
        trials_per_round=args.trials,
        event_calls_per_sample=args.event_calls,
    )
    gate = (
        idle_preflight(args.physical_gpu, protocol, args.allow_contended)
        if args.mode == 'benchmark'
        else None
    )
    import torch
    import triton

    from controlled.runners import Bound, LibraryBound

    if not torch.cuda.is_available():
        raise RuntimeError('A CUDA GPU is required')
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(0.05)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    torch.set_float32_matmul_precision('highest')
    torch._inductor.config.compile_threads = 1
    protocol = Protocol(
        rounds=args.rounds,
        calls_per_graph=args.calls,
        trials_per_round=args.trials,
        event_calls_per_sample=args.event_calls,
    )
    run_id = args.run_id or timestamp().replace(':', '').replace('+', '_')
    artifacts = PARENT / '.artifacts/controlled' / run_id
    artifacts.mkdir(parents=True, exist_ok=True)
    # Preparation diagnostics stay ignored; only actual benchmark data goes
    # into the tracked results directory.
    output = (
        artifacts if args.mode == 'prepare' else HERE / 'results'
    ) / f'{args.mode}_{run_id}.json'
    git = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    payload = {
        'schema_version': 2,
        'timing_methods': args.timing_methods,
        'timing_scope': {
            'cuda_events': 'ordinary launches between device events; can include host dispatch gaps',
            'cuda_graph': 'repeated captured calls, replay time divided by captured calls',
        },
        'run_id': run_id,
        'mode': args.mode,
        'started': timestamp(),
        'git_base': git,
        'source_sha256': source_hashes(HERE),
        'protocol': asdict(protocol),
        'device_physical': args.physical_gpu,
        'cuda_visible_devices': os.environ['CUDA_VISIBLE_DEVICES'],
        'torch': torch.__version__,
        'triton': triton.__version__,
        'cuda_runtime_build': torch.version.cuda,
        'compute_capability': torch.cuda.get_device_capability(),
        'cute_distribution': __import__('importlib.metadata', fromlist=['version']).version(
            'nvidia-cutlass-dsl'
        ),
        'nvcc': subprocess.check_output(
            [str(Path(os.environ['CUDA_HOME']) / 'bin/nvcc'), '--version'], text=True
        ),
        'contracts': [asdict(c) for c in configs],
        'benchmark_shapes': args.shapes or SHAPES,
        'large_shape_policy': 'default direct/shared limited to1024; explicit --shapes overrides',
        'correctness': [],
        'assembly': [],
        'library_preparation': [],
        'measurements': [],
        'telemetry_initial': telemetry(args.physical_gpu),
        'status': 'running',
    }
    atomic_json(output, payload)
    try:
        # One shared A/B/C allocation per case across all implementations.
        for case_id, shape in enumerate(SMOKE_SHAPES):
            by_dtype = {}
            for cfg in configs:
                if cfg.input_dtype not in by_dtype:
                    by_dtype[cfg.input_dtype] = inputs(
                        shape, protocol.seed + case_id, cfg.input_dtype
                    )
                a, b, out, storage, guard = by_dtype[cfg.input_dtype]
                baseline = None
                for backend in backends_for(cfg):
                    runner = Bound(
                        backend,
                        cfg,
                        a,
                        b,
                        out,
                        artifacts / 'correctness' / f'{shape}' / f'{backend}_{cfg.stage}',
                    )
                    result = correctness(runner, a, b, out, storage, guard)
                    current = out.cpu()
                    if baseline is None:
                        baseline = current.clone()
                    result['exact_numeric_match_first_backend'] = bool(
                        torch.equal(current, baseline)
                    )
                    if cfg.family == 'simt' and not result['exact_numeric_match_first_backend']:
                        raise AssertionError(f'Backend FMA results differ: {runner.name}, {shape}')
                    payload['correctness'].append(
                        {'implementation': runner.name, 'shape': shape, **result}
                    )
                    print('correct', runner.name, shape, flush=True)
            atomic_json(output, payload)
        # Capture inspection and exact assembly for a regular and a tail case.
        for shape in ((128, 128, 128), (65, 67, 35)):
            by_dtype = {}
            for cfg in configs:
                if cfg.input_dtype not in by_dtype:
                    by_dtype[cfg.input_dtype] = inputs(shape, protocol.seed, cfg.input_dtype)
                a, b, out, storage, guard = by_dtype[cfg.input_dtype]
                for backend in backends_for(cfg):
                    folder = (
                        artifacts
                        / 'assembly'
                        / ('x'.join(map(str, shape)))
                        / f'{backend}_{cfg.stage}'
                    )
                    runner = Bound(backend, cfg, a, b, out, folder)
                    runner()
                    torch.cuda.current_stream().synchronize()
                    metadata = runner.validate_contract(runner.assembly())
                    graph, graph_info = capture(runner, protocol)
                    runner.validate_capture(graph_info)
                    del graph
                    payload['assembly'].append(
                        {
                            'implementation': runner.name,
                            'shape': shape,
                            'artifact_path': str(folder.relative_to(ROOT)),
                            'resources': metadata,
                            'capture': graph_info,
                        }
                    )
                    print('assembly/capture', runner.name, shape, flush=True)
            atomic_json(output, payload)
        if args.library_reference:
            # Compile and verify both library paths before reserving a quiet
            # timing window. These calls are correctness/capture checks only.
            for shape in ((128, 128, 128), (65, 67, 35)):
                for dtype_name in ('float32', 'float16'):
                    a, b, out, storage, guard = inputs(shape, protocol.seed, dtype_name)
                    for compiled in (False, True):
                        runner = LibraryBound(a, b, out, compiled=compiled)
                        check = correctness(runner, a, b, out, storage, guard)
                        graph, info = capture(runner, protocol, expected_kernel_calls=None)
                        del graph
                        payload['library_preparation'].append(
                            {
                                'implementation': runner.name,
                                'shape': shape,
                                'input_dtype': dtype_name,
                                'correctness': check,
                                'capture': info,
                                'comparison_family': 'library_reference',
                            }
                        )
                        atomic_json(output, payload)
                        print('library prepared', runner.name, dtype_name, shape, flush=True)
        if args.mode == 'prepare':
            payload['status'] = 'prepared'
            payload['finished'] = timestamp()
            atomic_json(output, payload)
            print('PREPARED; NO PERFORMANCE MEASUREMENTS:', output, flush=True)
            return output
        payload['idle_preflight'] = gate
        atomic_json(output, payload)
        # Every stage/shape block includes the same library control. It is not
        # represented as a lane-matched backend in results or comparisons.
        for shape_id, shape in enumerate(args.shapes or SHAPES):
            by_dtype = {}
            for cfg in configs:
                if args.shapes is None and max(shape) > 1024 and cfg.stage in ('direct', 'shared'):
                    continue
                if cfg.input_dtype not in by_dtype:
                    by_dtype[cfg.input_dtype] = inputs(
                        shape, protocol.seed + 1000 + shape_id, cfg.input_dtype
                    )
                a, b, out, storage, guard = by_dtype[cfg.input_dtype]
                reference = a.float() @ b.float()
                runners = {}
                captures = {}
                resources = {}
                for backend in backends_for(cfg):
                    runner = Bound(
                        backend,
                        cfg,
                        a,
                        b,
                        out,
                        artifacts
                        / 'benchmark'
                        / ('x'.join(map(str, shape)))
                        / f'{backend}_{cfg.stage}',
                    )
                    runner()
                    torch.cuda.current_stream().synchronize()
                    torch.testing.assert_close(out, reference, rtol=2e-4, atol=2e-4)
                    resources[runner.name] = runner.validate_contract(runner.assembly())
                    runners[runner.name] = runner
                if args.library_reference:
                    for compiled in (False, True):
                        control = LibraryBound(a, b, out, compiled=compiled)
                        control()
                        torch.cuda.current_stream().synchronize()
                        torch.testing.assert_close(out, reference, rtol=2e-4, atol=2e-4)
                        runners[control.name] = control
                graphs = {}
                for name, runner in runners.items():
                    graphs[name], captures[name] = capture(
                        runner,
                        protocol,
                        expected_kernel_calls=None if name.startswith('torch') else 1,
                    )
                for name, runner in runners.items():
                    if not name.startswith('torch'):
                        runner.validate_capture(captures[name])
                reference_name = (
                    f'cuda_{cfg.stage}' if 'cuda' in backends_for(cfg) else next(iter(runners))
                )
                for timing_method in args.timing_methods:
                    targets = graphs if timing_method == 'cuda_graph' else runners
                    observations, snapshots = interleaved(
                        targets, protocol, args.physical_gpu, timing_method
                    )
                    contaminated = any(s.get('foreign_compute_pids') for s in snapshots)
                    classification = (
                        'contended_diagnostic' if contaminated else gate['classification']
                    )
                    comparisons = [
                        paired_ratio(observations, reference_name, name)
                        for name in runners
                        if name != reference_name
                    ]
                    payload['measurements'].append(
                        {
                            'shape': shape,
                            'config': asdict(cfg),
                            'timing_method': timing_method,
                            'classification': classification,
                            'precision': {
                                'input': cfg.input_dtype,
                                'accumulator': 'float32',
                                'output': 'float32',
                                'tf32': False,
                            },
                            'matrix_footprint_bytes': (
                                (shape[0] * shape[2] + shape[2] * shape[1])
                                * (2 if cfg.input_dtype == 'float16' else 4)
                                + shape[0] * shape[1] * 4
                            ),
                            'observations': observations,
                            'summary': summarize(observations),
                            'paired_comparisons': comparisons,
                            'capture': captures,
                            'resources': resources,
                            'snapshots': snapshots,
                        }
                    )
                    atomic_json(output, payload)
                    if contaminated and not args.allow_contended:
                        payload['status'] = 'stopped_gpu_became_occupied'
                        payload['finished'] = timestamp()
                        atomic_json(output, payload)
                        print('STOPPED: other GPU process appeared; partial block is diagnostic')
                        return output
                del graphs, runners
        payload['status'] = 'completed'
        payload['finished'] = timestamp()
        atomic_json(output, payload)
        print('COMPLETED:', output, flush=True)
        return output
    except Exception as exc:
        payload['status'] = 'failed'
        payload['failure'] = {'type': type(exc).__name__, 'message': str(exc)[:2000]}
        payload['finished'] = timestamp()
        atomic_json(output, payload)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=('prepare', 'benchmark'), default='prepare')
    parser.add_argument('--physical-gpu', type=int, default=1)
    parser.add_argument(
        '--backends',
        nargs='+',
        choices=('cuda', 'cute', 'gluon'),
        default=['cuda', 'cute', 'gluon'],
    )
    parser.add_argument(
        '--stages',
        nargs='+',
        choices=[c.stage for c in CONFIGS],
        default=[c.stage for c in CONFIGS],
    )
    parser.add_argument('--rounds', type=int, default=12)
    parser.add_argument('--calls', type=int, default=8, help='Calls captured per CUDA graph')
    parser.add_argument(
        '--event-calls', type=int, default=1, help='Ordinary calls per event timing sample'
    )
    parser.add_argument(
        '--timing-methods',
        nargs='+',
        choices=('cuda_events', 'cuda_graph'),
        default=['cuda_events'],
    )
    parser.add_argument('--trials', type=int, default=3)
    parser.add_argument('--library-reference', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--allow-contended', action='store_true')
    parser.add_argument('--run-id')
    parser.add_argument('--shapes', nargs='+', type=shape_argument, help='Timing cases MxNxK')
    args = parser.parse_args()
    if min(args.rounds, args.calls, args.trials, args.event_calls) < 1:
        parser.error('rounds/calls/trials must be positive')
    with open('/tmp/nlogvi-h100-experiments.lock', 'a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        run(args)


if __name__ == '__main__':
    main()
