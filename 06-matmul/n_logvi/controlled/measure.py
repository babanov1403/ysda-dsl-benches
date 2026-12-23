"""Timing protocol shared by all controlled GEMM implementations.

Only observations and machine facts are returned here. Interpretation belongs
in local ignored reports, not in this module or in result files.
"""

from __future__ import annotations

import csv
import io
import os
import random
import statistics
import subprocess
import time
from dataclasses import dataclass
from datetime import UTC, datetime


@dataclass(frozen=True)
class Protocol:
    seed: int = 20261223
    warmup_calls: int = 5
    calls_per_graph: int = 8
    event_calls_per_sample: int = 1
    rounds: int = 12
    trials_per_round: int = 3
    cooldown_seconds: float = 0.1
    cache_policy: str = 'warm_reuse'
    idle_threshold_percent: int = 5
    idle_samples: int = 3
    idle_sample_interval: float = 1.0


def timestamp():
    return datetime.now(UTC).isoformat()


def telemetry(physical_gpu):
    fields = [
        'index',
        'uuid',
        'name',
        'memory.used',
        'memory.total',
        'utilization.gpu',
        'clocks.sm',
        'clocks.mem',
        'power.draw',
        'temperature.gpu',
        'driver_version',
    ]
    command = [
        'nvidia-smi',
        '--query-gpu=' + ','.join(fields),
        '--format=csv,noheader,nounits',
        '-i',
        str(physical_gpu),
    ]
    result = subprocess.run(command, capture_output=True, text=True, check=True, timeout=15)
    row = next(csv.reader(io.StringIO(result.stdout)))
    gpu = {k: v.strip() for k, v in zip(fields, row)}
    for key in (
        'index',
        'memory.used',
        'memory.total',
        'utilization.gpu',
        'clocks.sm',
        'clocks.mem',
        'temperature.gpu',
    ):
        try:
            gpu[key] = int(gpu[key])
        except ValueError:
            pass
    apps = subprocess.run(
        [
            'nvidia-smi',
            '--query-compute-apps=gpu_uuid,pid,used_gpu_memory',
            '--format=csv,noheader,nounits',
        ],
        capture_output=True,
        text=True,
        check=True,
        timeout=15,
    )
    processes = []
    for app in csv.reader(io.StringIO(apps.stdout)):
        if len(app) >= 3 and app[0].strip() == gpu['uuid']:
            processes.append({'pid': int(app[1].strip()), 'memory_mib': app[2].strip()})
    return {'timestamp': timestamp(), 'gpu': gpu, 'compute_processes': processes}


def idle_preflight(physical_gpu, protocol, allow_contended=False):
    snapshots = []
    for i in range(protocol.idle_samples):
        snapshots.append(telemetry(physical_gpu))
        if i + 1 < protocol.idle_samples:
            time.sleep(protocol.idle_sample_interval)
    unoccupied = all(not s['compute_processes'] for s in snapshots)
    quiet = all(
        isinstance(s['gpu']['utilization.gpu'], int)
        and s['gpu']['utilization.gpu'] <= protocol.idle_threshold_percent
        for s in snapshots
    )
    if (not quiet or not unoccupied) and not allow_contended:
        raise RuntimeError(
            'GPU is active. Benchmark not started. Use a quiet window; '
            '--allow-contended is diagnostic only.'
        )
    return {
        'classification': 'unoccupied_quiet_window'
        if quiet and unoccupied
        else 'contended_diagnostic',
        'snapshots': snapshots,
        'exclusive_access_guaranteed': False,
    }


def capture(fn, protocol, expected_kernel_calls=1):
    import torch
    from cuda.bindings import driver as cuda

    for _ in range(protocol.warmup_calls):
        fn()
    torch.cuda.current_stream().synchronize()
    graph = torch.cuda.CUDAGraph(keep_graph=True)
    with torch.cuda.graph(graph):
        for _ in range(protocol.calls_per_graph):
            fn()
    status, _, count = cuda.cuGraphGetNodes(cuda.CUgraph(graph.raw_cuda_graph()), 0)
    if int(status) != 0 or count == 0:
        raise RuntimeError('CUDA graph capture failed or is empty')
    status, nodes, actual_count = cuda.cuGraphGetNodes(cuda.CUgraph(graph.raw_cuda_graph()), count)
    if int(status) != 0:
        raise RuntimeError('Cannot inspect captured CUDA graph')
    types = []
    kernels = []
    for node in nodes[:actual_count]:
        status, kind = cuda.cuGraphNodeGetType(node)
        if int(status) != 0:
            raise RuntimeError('Cannot inspect CUDA graph node type')
        types.append(int(kind))
        if int(kind) == 0:
            status, params = cuda.cuGraphKernelNodeGetParams(node)
            if int(status) != 0:
                raise RuntimeError('Cannot inspect actual kernel launch parameters')
            attrs = {}
            for label, attr in (
                ('num_regs', cuda.CUfunction_attribute.CU_FUNC_ATTRIBUTE_NUM_REGS),
                (
                    'static_shared_bytes',
                    cuda.CUfunction_attribute.CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES,
                ),
                ('local_bytes', cuda.CUfunction_attribute.CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES),
                (
                    'max_threads_per_block',
                    cuda.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK,
                ),
            ):
                status, value = cuda.cuFuncGetAttribute(attr, params.func)
                if int(status) != 0:
                    raise RuntimeError(f'Cannot query kernel resource {label}')
                attrs[label] = value
            kernels.append(
                {
                    'grid': [params.gridDimX, params.gridDimY, params.gridDimZ],
                    'block': [params.blockDimX, params.blockDimY, params.blockDimZ],
                    'dynamic_shared_bytes': params.sharedMemBytes,
                    **attrs,
                }
            )
    # Driver API CU_GRAPH_NODE_TYPE_KERNEL == 0. Controlled custom calls must
    # contain exactly the expected kernels and no allocation/copy/host nodes.
    if expected_kernel_calls is not None:
        expected = expected_kernel_calls * protocol.calls_per_graph
        if len(types) != expected or any(kind != 0 for kind in types):
            raise RuntimeError(f'Unexpected captured work: {types}; expected {expected} kernels')
    graph.instantiate()
    graph.replay()
    torch.cuda.current_stream().synchronize()
    return graph, {
        'node_types': types,
        'nodes': actual_count,
        'calls_per_graph': protocol.calls_per_graph,
        'kernel_launches': kernels,
    }


def interleaved(targets, protocol, physical_gpu, timing_method='cuda_events'):
    """Randomized cyclic blocks: each round contains every implementation.

    Compare round medians as paired observations. Individual replay samples
    within a round are retained, but are not independent bootstrap units.
    """
    import torch

    rng = random.Random(protocol.seed)
    if timing_method not in ('cuda_events', 'cuda_graph'):
        raise ValueError(timing_method)
    calls = (
        protocol.calls_per_graph
        if timing_method == 'cuda_graph'
        else protocol.event_calls_per_sample
    )
    base = list(targets)
    rng.shuffle(base)
    observations = []
    snapshots = []
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    for round_id in range(protocol.rounds):
        order = base[round_id % len(base) :] + base[: round_id % len(base)]
        if (round_id // len(base)) % 2:
            order = list(reversed(order))
        before = {'round': round_id, 'phase': 'before', **telemetry(physical_gpu)}
        before['foreign_compute_pids'] = [
            p['pid'] for p in before['compute_processes'] if p['pid'] != os.getpid()
        ]
        snapshots.append(before)
        for position, name in enumerate(order):
            samples = []
            for trial in range(protocol.trials_per_round):
                start.record()
                if timing_method == 'cuda_graph':
                    targets[name].replay()
                else:
                    for _ in range(calls):
                        targets[name]()
                end.record()
                end.synchronize()
                samples.append(start.elapsed_time(end) * 1000 / calls)
            observations.append(
                {
                    'round': round_id,
                    'timing_method': timing_method,
                    'position': position,
                    'implementation': name,
                    'median_us': statistics.median(samples),
                    'samples_us': samples,
                }
            )
        after = {'round': round_id, 'phase': 'after', **telemetry(physical_gpu)}
        after['foreign_compute_pids'] = [
            p['pid'] for p in after['compute_processes'] if p['pid'] != os.getpid()
        ]
        snapshots.append(after)
        if before['foreign_compute_pids'] or after['foreign_compute_pids']:
            # Retain this partial series as contaminated, then let the caller
            # stop the session. A startup check cannot ensure an idle window.
            break
        if protocol.cooldown_seconds:
            time.sleep(protocol.cooldown_seconds)
    return observations, snapshots


def paired_ratio(observations, reference, candidate, seed=20261223, resamples=5000):
    """reference_us / candidate_us; >1 means candidate faster. Round bootstrap."""
    ref = {r['round']: r['median_us'] for r in observations if r['implementation'] == reference}
    other = {r['round']: r['median_us'] for r in observations if r['implementation'] == candidate}
    keys = sorted(ref.keys() & other.keys())
    if len(keys) < 3:
        return {'paired_rounds': len(keys), 'status': 'insufficient_rounds'}
    ratios = [ref[k] / other[k] for k in keys]
    rng = random.Random(seed)
    bootstrap = sorted(
        statistics.median(rng.choices(ratios, k=len(ratios))) for _ in range(resamples)
    )
    return {
        'paired_rounds': len(keys),
        'reference': reference,
        'candidate': candidate,
        'median_ratio': statistics.median(ratios),
        'ci95_low': bootstrap[int(0.025 * resamples)],
        'ci95_high': bootstrap[min(resamples - 1, int(0.975 * resamples))],
        'resampling_unit': 'round',
        'paired_ratios': ratios,
    }


def summarize(observations):
    result = []
    for name in dict.fromkeys(r['implementation'] for r in observations):
        values = sorted(r['median_us'] for r in observations if r['implementation'] == name)
        result.append(
            {
                'implementation': name,
                'median_us': statistics.median(values),
                'min_round_us': values[0],
                'max_round_us': values[-1],
                'rounds': len(values),
            }
        )
    return result
