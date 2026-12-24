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

SMOKE_SHAPES = (
    (1, 1, 1),
    (3, 5, 7),
    (16, 16, 16),
    (17, 19, 23),
    (65, 67, 35),
    # A and B have independent row-pitch alignment. Exercise both mixed
    # cases, plus aligned packs on a K-tail and a partial M/N output tile.
    (65, 68, 35),
    (65, 67, 36),
    (65, 68, 36),
    (19, 17, 0),
)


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


# These are the generated-kernel sources whose identity matters when a
# correctness/capture preparation is reused.  Harness edits must not force a
# costly re-preparation, but a kernel edit must always do so.
KERNEL_SOURCE_FILES = frozenset(
    {
        'cuda.cu',
        'cuda_smoke.py',
        'cute.py',
        'gluon.py',
        'auto_triton.py',
        'config.py',
        'runners.py',
        'tensor_cuda.cu',
        'tensor_cuda_smoke.py',
        'tensor_cute.py',
        'tensor_gluon.py',
    }
)


def kernel_source_hashes():
    hashes = source_hashes(HERE)
    return {name: digest for name, digest in hashes.items() if name in KERNEL_SOURCE_FILES}


def read_json(path, label):
    try:
        with Path(path).open() as handle:
            return json.load(handle)
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f'Cannot read {label} JSON {path}: {exc}') from exc


def payload_device_name(payload):
    """Read both current and pre-``device_name`` prepare schemas."""
    return payload.get('device_name') or payload.get('telemetry_initial', {}).get('gpu', {}).get(
        'name'
    )


def validate_prepared_checks(path, current):
    """Validate provenance for a reused prepare-only artifact.

    Preparation is reusable only across unchanged generated-kernel sources and
    an identical CUDA/Python/device environment.  It deliberately excludes
    harness hashes: benchmark protocol and resume validation cover those later.
    """
    prepared = read_json(path, 'prepared-checks')
    if prepared.get('status') != 'prepared':
        raise RuntimeError('--prepared-checks requires a JSON payload with status="prepared"')
    if payload_device_name(prepared) != payload_device_name(current):
        raise RuntimeError(
            '--prepared-checks incompatible device name: '
            f'{payload_device_name(prepared)!r} != {payload_device_name(current)!r}'
        )
    for key in (
        'torch',
        'triton',
        'cuda_runtime_build',
        'compute_capability',
        'cute_distribution',
    ):
        if prepared.get(key) != current.get(key):
            raise RuntimeError(
                f'--prepared-checks incompatible {key}: '
                f'{prepared.get(key)!r} != {current.get(key)!r}'
            )
    expected = kernel_source_hashes()
    actual_all = prepared.get('source_sha256', {})
    actual = {name: actual_all.get(name) for name in expected}
    if actual != expected:
        changed = [name for name in expected if actual.get(name) != expected[name]]
        raise RuntimeError(
            '--prepared-checks kernel source mismatch: ' + ', '.join(sorted(changed))
        )
    return {
        'path': str(Path(path).resolve()),
        'run_id': prepared.get('run_id'),
        'status': prepared['status'],
        'kernel_source_sha256': expected,
    }


def measurement_key(block):
    return (
        tuple(block['shape']),
        block['config']['stage'],
        block['timing_method'],
    )


def is_complete_eligible_block(block):
    return bool(block.get('complete_block')) and block.get('classification') in {
        'unoccupied_quiet_window',
        'quiet_window_with_idle_residents',
    }


def validate_resume(path, current):
    """Load only complete, quiet blocks from a strictly compatible run."""
    previous = read_json(path, 'resume-from')
    if previous.get('mode') != 'benchmark':
        raise RuntimeError('--resume-from requires a benchmark JSON payload')
    for key in (
        'source_sha256',
        'protocol',
        'contracts',
        'benchmark_shapes',
        'timing_methods',
        'device_physical',
        'torch',
        'triton',
        'cuda_runtime_build',
        'compute_capability',
        'cute_distribution',
        'benchmark_options',
        'memory_fraction',
    ):
        if previous.get(key) != current.get(key):
            raise RuntimeError(
                f'--resume-from incompatible {key}: {previous.get(key)!r} != {current.get(key)!r}'
            )
    reusable = [
        block for block in previous.get('measurements', []) if is_complete_eligible_block(block)
    ]
    copied = []
    for block in reusable:
        copied.append(
            {
                **block,
                'provenance': {
                    **block.get('provenance', {}),
                    'reused_from': str(Path(path).resolve()),
                    'reused_from_run_id': previous.get('run_id'),
                },
            }
        )
    return {
        'path': str(Path(path).resolve()),
        'run_id': previous.get('run_id'),
        'reused_blocks': copied,
        'skipped_incomplete_or_contaminated_blocks': len(previous.get('measurements', []))
        - len(reusable),
    }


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


def verify_benchmark_output(runner, out, reference, storage, guard):
    """Verify fresh writes, including tails, without entering the timed region.

    All implementations share C. Poisoning it prevents a preceding correct
    implementation from masking missing writes in the next implementation.
    This also works for a captured graph's replay callable.
    """
    import torch

    out.fill_(float('nan'))
    runner()
    if out.is_cuda:
        torch.cuda.current_stream(out.device).synchronize()
    torch.testing.assert_close(out, reference, rtol=2e-4, atol=2e-4)
    if not bool((storage[:guard] == 12345.0).all()):
        raise AssertionError('Output prefix canary was overwritten')
    if not bool((storage[-guard:] == 12345.0).all()):
        raise AssertionError('Output suffix canary was overwritten')
    return {
        'status': 'passed',
        'output_initialized_nan': True,
        'output_canaries_intact': True,
        'rtol': 2e-4,
        'atol': 2e-4,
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


def cuda_memory_snapshot(torch):
    """Byte counters from the process allocator; queried outside timed events."""
    return {
        'allocated': torch.cuda.memory_allocated(),
        'reserved': torch.cuda.memory_reserved(),
        'max_allocated_process': torch.cuda.max_memory_allocated(),
        'max_reserved_process': torch.cuda.max_memory_reserved(),
    }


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
        idle_threshold_percent=args.idle_threshold_percent,
        resident_boundary_seconds=args.resident_boundary_seconds,
    )
    gate = (
        idle_preflight(
            args.physical_gpu,
            protocol,
            args.allow_contended,
            idle_resident_pids=args.idle_resident_pids,
        )
        if args.mode == 'benchmark'
        else None
    )
    import torch
    import triton

    from controlled.runners import Bound, LibraryBound

    if not torch.cuda.is_available():
        raise RuntimeError('A CUDA GPU is required')
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(args.memory_fraction)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    torch.set_float32_matmul_precision('highest')
    torch._inductor.config.compile_threads = 1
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
        'kernel_source_sha256': kernel_source_hashes(),
        'protocol': asdict(protocol),
        'device_physical': args.physical_gpu,
        'device_name': torch.cuda.get_device_name(),
        'cuda_visible_devices': os.environ['CUDA_VISIBLE_DEVICES'],
        'memory_fraction': args.memory_fraction,
        'torch': torch.__version__,
        'triton': triton.__version__,
        'cuda_runtime_build': torch.version.cuda,
        'compute_capability': list(torch.cuda.get_device_capability()),
        'cute_distribution': __import__('importlib.metadata', fromlist=['version']).version(
            'nvidia-cutlass-dsl'
        ),
        'nvcc': subprocess.check_output(
            [str(Path(os.environ['CUDA_HOME']) / 'bin/nvcc'), '--version'], text=True
        ),
        'contracts': [asdict(c) for c in configs],
        'benchmark_shapes': [list(shape) for shape in (args.shapes or SHAPES)],
        'large_shape_policy': 'default direct/shared limited to1024; explicit --shapes overrides',
        'benchmark_options': {
            'backends': list(args.backends),
            'library_reference': args.library_reference,
            'idle_resident_baseline_pids': list(args.idle_resident_pids or ()),
            'allow_contended': args.allow_contended,
        },
        'correctness': [],
        'assembly': [],
        'library_preparation': [],
        'measurements': [],
        'provenance': {
            'idle_resident_baseline_pids': list(args.idle_resident_pids or ()),
            'prepared_checks': None,
            'resume_from': None,
        },
        'telemetry_initial': telemetry(args.physical_gpu),
        'status': 'running',
    }
    prepared_provenance = (
        validate_prepared_checks(args.prepared_checks, payload) if args.prepared_checks else None
    )
    if prepared_provenance:
        payload['provenance']['prepared_checks'] = prepared_provenance
    resume = validate_resume(args.resume_from, payload) if args.resume_from else None
    if resume:
        payload['provenance']['resume_from'] = {
            key: value for key, value in resume.items() if key != 'reused_blocks'
        }
        payload['measurements'].extend(resume['reused_blocks'])
    completed_measurement_keys = {
        measurement_key(block) for block in (resume['reused_blocks'] if resume else ())
    }
    atomic_json(output, payload)
    try:
        # A validated prepare artifact lets a later quiet-window run skip this
        # expensive compilation/correctness phase.  Per-case benchmark
        # correctness and graph capture below still run before any timing.
        if not (args.mode == 'benchmark' and prepared_provenance):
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
                            raise AssertionError(
                                f'Backend FMA results differ: {runner.name}, {shape}'
                            )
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
                pending_timing_methods = [
                    method
                    for method in args.timing_methods
                    if (tuple(shape), cfg.stage, method) not in completed_measurement_keys
                ]
                if not pending_timing_methods:
                    # The exact complete, quiet block was copied from
                    # --resume-from above; do not capture or launch it again.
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
                output_checks = {}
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
                    output_checks[runner.name] = verify_benchmark_output(
                        runner, out, reference, storage, guard
                    )
                    resources[runner.name] = runner.validate_contract(runner.assembly())
                    runners[runner.name] = runner
                if args.library_reference:
                    for compiled in (False, True):
                        control = LibraryBound(a, b, out, compiled=compiled)
                        output_checks[control.name] = verify_benchmark_output(
                            control, out, reference, storage, guard
                        )
                        runners[control.name] = control
                graphs = {}
                for name, runner in runners.items():
                    graphs[name], captures[name] = capture(
                        runner,
                        protocol,
                        expected_kernel_calls=None if name.startswith('torch') else 1,
                    )
                    output_checks[name]['graph_replay'] = verify_benchmark_output(
                        graphs[name].replay, out, reference, storage, guard
                    )
                for name, runner in runners.items():
                    if not name.startswith('torch'):
                        runner.validate_capture(captures[name])
                reference_name = (
                    f'cuda_{cfg.stage}' if 'cuda' in backends_for(cfg) else next(iter(runners))
                )
                for timing_method in pending_timing_methods:
                    targets = graphs if timing_method == 'cuda_graph' else runners
                    observations, snapshots = interleaved(
                        targets,
                        protocol,
                        args.physical_gpu,
                        timing_method,
                        idle_resident_pids=args.idle_resident_pids,
                        allow_contended=args.allow_contended,
                    )
                    contaminated = any(
                        not s.get('idle_resident_check', {}).get('eligible', False)
                        for s in snapshots
                    )
                    # Explicit diagnostic runs are never eligible quiet data,
                    # even if this particular sampled interval looked quiet.
                    classification = (
                        'contended_diagnostic'
                        if args.allow_contended or contaminated
                        else gate['classification']
                    )
                    complete_block = (
                        len({observation['round'] for observation in observations})
                        == protocol.rounds
                        and len(observations) == protocol.rounds * len(targets)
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
                            'correctness': output_checks,
                            'snapshots': snapshots,
                            'allocator_memory_bytes': cuda_memory_snapshot(torch),
                            # Completeness says that every requested timing
                            # round was sampled.  Quiet eligibility stays
                            # separate so a full diagnostic block can never
                            # be resumed as a quiet measurement.
                            'complete_block': complete_block,
                            'quiet_block': complete_block and not contaminated,
                            'provenance': {
                                'reused_from': None,
                                'prepared_checks': prepared_provenance,
                                'idle_resident_baseline_pids': list(args.idle_resident_pids or ()),
                            },
                        }
                    )
                    atomic_json(output, payload)
                    if contaminated and not args.allow_contended:
                        payload['status'] = 'stopped_gpu_became_occupied'
                        payload['finished'] = timestamp()
                        atomic_json(output, payload)
                        print(
                            'STOPPED: resident/activity validation failed; partial block is diagnostic'
                        )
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
    parser.add_argument(
        '--memory-fraction',
        type=float,
        default=0.05,
        help='Per-process PyTorch allocator fraction (default: 0.05)',
    )
    parser.add_argument('--allow-contended', action='store_true')
    parser.add_argument(
        '--idle-threshold-percent',
        type=int,
        default=5,
        help='Maximum GPU and memory utilization for a quiet sample (default: 5)',
    )
    parser.add_argument(
        '--resident-boundary-seconds',
        type=float,
        default=2.2,
        help='Quiescent NVML/pmon boundary outside timed events (default: 2.2)',
    )
    parser.add_argument(
        '--idle-resident-pids',
        nargs='+',
        type=int,
        default=None,
        help=(
            'Observed idle foreign CUDA-context PIDs. This is a baseline, not a '
            'sharing allowlist: each known sample must stay idle and new PIDs stop timing.'
        ),
    )
    parser.add_argument(
        '--prepared-checks',
        type=Path,
        help='Prepared JSON to reuse after kernel-source and environment validation',
    )
    parser.add_argument(
        '--resume-from',
        type=Path,
        help='Strictly compatible benchmark JSON; reuse only complete quiet blocks',
    )
    parser.add_argument('--run-id')
    parser.add_argument('--shapes', nargs='+', type=shape_argument, help='Timing cases MxNxK')
    args = parser.parse_args()
    if min(args.rounds, args.calls, args.trials, args.event_calls) < 1:
        parser.error('rounds/calls/trials must be positive')
    if not 0 < args.memory_fraction <= 1:
        parser.error('memory-fraction must be in (0, 1]')
    if not 0 <= args.idle_threshold_percent <= 100:
        parser.error('idle-threshold-percent must be in [0, 100]')
    if args.resident_boundary_seconds < 0:
        parser.error('resident-boundary-seconds must be nonnegative')
    if args.idle_resident_pids and min(args.idle_resident_pids) <= 0:
        parser.error('idle-resident-pids must be positive PIDs')
    if args.prepared_checks and args.mode != 'benchmark':
        parser.error('--prepared-checks is only meaningful with --mode benchmark')
    if args.resume_from and args.mode != 'benchmark':
        parser.error('--resume-from is only meaningful with --mode benchmark')
    with open('/tmp/nlogvi-h100-experiments.lock', 'a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        run(args)


if __name__ == '__main__':
    main()
