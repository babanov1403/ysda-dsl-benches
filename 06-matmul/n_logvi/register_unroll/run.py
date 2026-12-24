"""Bounded paired register-K-loop-unroll control; no performance claim in code."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
NLOGVI = HERE.parent
ROOT = NLOGVI.parents[1]
for p in (ROOT, NLOGVI):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
from controlled.measure import (
    Protocol,
    capture,
    idle_preflight,
    interleaved,
    paired_ratio,
    summarize,
    telemetry,
)

LOCK = Path('/tmp/nlogvi-h100-experiments.lock')
SHAPES = ((128, 128, 128), (512, 512, 512), (1024, 1024, 1024), (255, 257, 259))
US = (1, 4, 8, 32)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def atomic(path, x):
    path.parent.mkdir(parents=True, exist_ok=True)
    t = path.with_suffix('.tmp')
    t.write_text(json.dumps(x, indent=2))
    t.replace(path)


def inp(torch, s, seed):
    m, n, k = s
    g = torch.Generator(device='cuda').manual_seed(seed)
    a = torch.randn((m, k), device='cuda', generator=g) * 0.25
    b = torch.randn((k, n), device='cuda', generator=g) * 0.25
    guard = 32
    store = torch.full((m * n + 2 * guard,), 12345.0, device='cuda')
    return a, b, store[guard:-guard].view(m, n), store, guard


def check(torch, fn, a, b, o, store, g, ref=None):
    o.fill_(float('nan'))
    aa = a.clone()
    bb = b.clone()
    fn()
    torch.cuda.current_stream().synchronize()
    ref = (aa.cpu().double() @ bb.cpu().double()).float() if ref is None else ref
    torch.testing.assert_close(o.cpu(), ref, rtol=2e-4, atol=2e-4)
    torch.testing.assert_close(a, aa, rtol=0, atol=0)
    torch.testing.assert_close(b, bb, rtol=0, atol=0)
    if not bool((store[:g] == 12345.0).all() and (store[-g:] == 12345.0).all()):
        raise AssertionError('C canary overwritten')
    return ref


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--mode', choices=('prepare', 'benchmark'), default='prepare')
    p.add_argument('--physical-gpu', type=int, default=1)
    p.add_argument('--allow-contended', action='store_true')
    p.add_argument('--run-id')
    p.add_argument('--rounds', type=int, default=12)
    p.add_argument('--trials', type=int, default=3)
    p.add_argument('--memory-fraction', type=float, default=0.025)
    p.add_argument('--timeout-note', default='launcher should impose its own bounded timeout')
    x = p.parse_args()
    if x.physical_gpu < 0 or x.rounds < 1 or x.trials < 1 or not 0 < x.memory_fraction <= 1:
        p.error('physical GPU must be nonnegative; invalid timing or memory bounds')
    with LOCK.open('w') as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        os.environ['CUDA_VISIBLE_DEVICES'] = str(x.physical_gpu)
        os.environ.setdefault('MAX_JOBS', '1')
        os.environ.setdefault('TORCH_CUDA_ARCH_LIST', '9.0a')
        import torch
        import triton

        from register_unroll.kernels import CudaVariant, controls

        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise RuntimeError('exactly one visible CUDA device required')
        if torch.cuda.get_device_capability()[0] != 9:
            raise RuntimeError('SM90/H100 is required')
        torch.set_num_threads(1)
        torch.cuda.set_per_process_memory_fraction(x.memory_fraction)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.set_float32_matmul_precision('highest')
        rid = x.run_id or datetime.now(UTC).strftime('register_unroll_%Y%m%dT%H%M%SZ')
        if not rid.replace('_', '').replace('-', '').isalnum():
            raise ValueError('run-id may contain only alphanumerics, _ and -')
        art = NLOGVI / '.artifacts' / 'register_unroll' / rid
        out = (
            (HERE / 'results' / f'benchmark_{rid}.json')
            if x.mode == 'benchmark'
            else art / 'prepare.json'
        )
        if out.exists():
            raise FileExistsError(f'run already exists: {out}')
        proto = Protocol(rounds=x.rounds, trials_per_round=x.trials)
        baseline = {
            n: sha(NLOGVI / 'controlled' / n)
            for n in (
                'cuda.cu',
                'cute.py',
                'gluon.py',
                'runners.py',
                'config.py',
                'measure.py',
                'assembly.py',
            )
        }
        own = {n: sha(HERE / n) for n in ('cuda.cu', 'kernels.py', 'run.py', '__init__.py')}
        data = {
            'schema_version': 1,
            'status': 'running',
            'mode': x.mode,
            'run_id': rid,
            'git_revision': subprocess.check_output(
                ['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True
            ).strip(),
            'shapes': [list(s) for s in SHAPES],
            'unrolls': list(US),
            'protocol': proto.__dict__,
            'source_sha256': {'controlled': baseline, 'register_unroll': own},
            'physical_gpu': x.physical_gpu,
            'device_name': torch.cuda.get_device_name(),
            'compute_capability': list(torch.cuda.get_device_capability()),
            'memory_fraction': x.memory_fraction,
            'torch': torch.__version__,
            'triton': triton.__version__,
            'cuda_runtime_build': torch.version.cuda,
            'timing_methods': ['cuda_graph', 'cuda_events'],
            'telemetry_initial': telemetry(x.physical_gpu),
            'correctness': [],
            'assembly': [],
            'measurements': [],
        }
        atomic(out, data)
        gate = (
            idle_preflight(x.physical_gpu, proto, x.allow_contended)
            if x.mode == 'benchmark'
            else None
        )
        try:
            for sid, s in enumerate(SHAPES):
                a, b, o, store, g = inp(torch, s, proto.seed + sid)
                rs = {
                    f'cuda_register_u{u}': CudaVariant(
                        u, a, b, o, art / 'kernels' / 'x'.join(map(str, s)) / f'cuda_u{u}'
                    )
                    for u in US
                }
                rs['cuda_register_u32_known_threads'] = CudaVariant(
                    32,
                    a,
                    b,
                    o,
                    art / 'kernels' / 'x'.join(map(str, s)) / 'cuda_u32_known_threads',
                    known_threads=True,
                )
                rs.update(
                    {
                        v.name: v
                        for v in controls(a, b, o, art / 'kernels' / 'x'.join(map(str, s))).values()
                    }
                )
                ref = None
                graphs = {}
                caps = {}
                resources = {}
                for name, r in rs.items():
                    ref = check(torch, r, a, b, o, store, g, ref)
                    graphs[name], caps[name] = capture(r, proto)
                    check(torch, graphs[name].replay, a, b, o, store, g, ref)
                    if hasattr(r, 'capture_contract'):
                        r.capture_contract(caps[name])
                    elif hasattr(r, 'validate_capture'):
                        r.validate_capture(caps[name])
                    metadata = r.assembly()
                    resources[name] = (
                        r.validate_contract(metadata)
                        if hasattr(r, 'validate_contract')
                        else metadata
                    )
                    data['correctness'].append(
                        {
                            'shape': list(s),
                            'implementation': name,
                            'poison_canary': 'passed',
                            'graph_replay': 'passed',
                        }
                    )
                data['assembly'].append({'shape': list(s), 'resources': resources, 'capture': caps})
                atomic(out, data)
                if x.mode == 'benchmark':
                    for method in ('cuda_graph', 'cuda_events'):
                        obs, snaps = interleaved(
                            graphs if method == 'cuda_graph' else rs,
                            proto,
                            x.physical_gpu,
                            method,
                            allow_contended=x.allow_contended,
                        )
                        complete = (
                            len(snaps) == 2 * x.rounds
                            and len(obs) == x.rounds * len(rs)
                            and all(
                                {z['round'] for z in obs if z['implementation'] == name}
                                == set(range(x.rounds))
                                for name in rs
                            )
                        )
                        quiet = all(z['idle_resident_check']['eligible'] for z in snaps)
                        data['measurements'].append(
                            {
                                'shape': list(s),
                                'timing_method': method,
                                'classification': 'contended_diagnostic'
                                if x.allow_contended or not quiet
                                else gate['classification'],
                                'complete_block': complete,
                                'quiet_block': complete and quiet,
                                'observations': obs,
                                'summary': summarize(obs) if complete else [],
                                'paired_comparisons': [
                                    paired_ratio(obs, 'cuda_register', n)
                                    for n in rs
                                    if n != 'cuda_register'
                                ]
                                if complete
                                else [],
                                'snapshots': snaps,
                                'capture': caps,
                                'resources': resources,
                            }
                        )
                        atomic(out, data)
                        if not complete and not x.allow_contended:
                            data['status'] = 'stopped_gpu_became_occupied'
                            atomic(out, data)
                            return
            data['status'] = 'prepared' if x.mode == 'prepare' else 'completed'
            data['telemetry_final'] = telemetry(x.physical_gpu)
            atomic(out, data)
        except Exception as e:
            data['status'] = 'failed'
            data['failure'] = {'type': type(e).__name__, 'message': str(e)[:2000]}
            atomic(out, data)
            raise


if __name__ == '__main__':
    main()
