"""Prepare or benchmark advanced Hopper GEMM implementations safely."""

from __future__ import annotations

import argparse
import contextlib
import fcntl
import hashlib
import importlib.metadata
import json
import os
import platform
import re
import subprocess
import sys
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
NLOGVI, ROOT = HERE.parent, HERE.parents[2]
for _path in (ROOT, NLOGVI):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))
LOCK = Path('/tmp/nlogvi-h100-experiments.lock')
BACKENDS = ('cuda', 'cute', 'gluon', 'triton_pointer', 'triton_tma', 'cute_vendor')
RAW = frozenset(('cuda', 'cute', 'gluon'))
CHECK_SHAPES = (
    (1, 1, 1),
    (16, 16, 16),
    (65, 67, 35),
    (65, 67, 129),
    (63, 65, 257),
    (128, 128, 128),
)
BENCH_SHAPES = (
    (128, 128, 128),
    (256, 256, 256),
    (512, 512, 512),
    (256, 1024, 512),
    (1024, 256, 512),
    (255, 257, 259),
    (2048, 2048, 2048),
    (4096, 4096, 4096),
)
CANARY, GUARD = 12345.0, 64


def shape(text):
    try:
        answer = tuple(map(int, text.lower().split('x')))
    except ValueError as exc:
        raise argparse.ArgumentTypeError('expected MxNxK') from exc
    if len(answer) != 3 or min(answer) < 1:
        raise argparse.ArgumentTypeError('M/N/K must be positive; zero-K TMA is not implemented')
    if max(*answer, answer[0] * answer[1], answer[0] * answer[2], answer[1] * answer[2]) >= 2**31:
        raise argparse.ArgumentTypeError('exceeds Int32 ABI')
    return answer


def configs(text):
    value = tuple(x.strip() for x in text.split(',') if x.strip())
    if set(value) - set(BACKENDS):
        raise argparse.ArgumentTypeError('unknown backend')
    return value


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode', choices=('prepare', 'benchmark'), default='prepare')
    p.add_argument('--physical-gpu', type=int, default=0)
    p.add_argument('--idle-resident-pids', default='')
    p.add_argument('--allow-contended', action='store_true')
    p.add_argument('--memory-fraction', type=float, default=0.025)
    p.add_argument(
        '--timing-methods',
        nargs='+',
        choices=('cuda_events', 'cuda_graph'),
        default=['cuda_graph'],
    )
    p.add_argument('--rounds', type=int, default=12)
    p.add_argument('--trials', type=int, default=3)
    p.add_argument('--selected-configs', type=configs, default=BACKENDS)
    p.add_argument('--triton-stages', nargs='+', type=int, default=(1, 2, 3))
    p.add_argument('--triton-group-m', nargs='+', type=int, default=(1, 4))
    p.add_argument('--triton-warp-specialize', action='store_true')
    p.add_argument('--triton-alignment-proof', action='store_true')
    p.add_argument('--shapes', nargs='+', type=shape)
    p.add_argument('--run-id')
    p.add_argument(
        '--self-test', action='store_true', help='run CPU fixture checks; never initializes CUDA'
    )
    a = p.parse_args(argv)
    if (
        a.physical_gpu < 0
        or not 0 < a.memory_fraction <= 1
        or a.rounds < 1
        or a.trials < 1
        or min((*a.triton_stages, *a.triton_group_m)) < 1
    ):
        p.error('invalid resource/timing limit')
    try:
        a.idle_resident_pids = tuple(
            sorted({int(x) for x in a.idle_resident_pids.split(',') if x.strip()})
        )
    except ValueError:
        p.error('idle PIDs must be integers')
    if a.run_id is not None and (
        not a.run_id or a.run_id in ('.', '..') or Path(a.run_id).name != a.run_id
    ):
        p.error('run-id must be a nonempty filename, without directories')
    return a


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True, default=str) + '\n')
    tmp.replace(path)


def sources():
    paths = [p for p in HERE.iterdir() if p.suffix in ('.py', '.cu')]
    # Include the imported timing/export/library adapter and the optional
    # vendor implementation, rather than hashing only thin launch wrappers.
    paths += [
        NLOGVI / 'controlled' / name
        for name in ('measure.py', 'assembly.py', 'runners.py', 'config.py')
    ]
    paths.append(NLOGVI / 'vendor' / 'hopper_dense_gemm.py')
    return {
        str(p.relative_to(NLOGVI)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(paths)
    }


def revision():
    try:
        return subprocess.run(
            ['git', 'rev-parse', 'HEAD'], cwd=ROOT, capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


@contextlib.contextmanager
def flock():
    with LOCK.open('w') as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        yield


def imports(a):
    # Must be before torch/backends. One physical GPU is remapped to cuda:0.
    os.environ['CUDA_VISIBLE_DEVICES'] = str(a.physical_gpu)
    os.environ['MAX_JOBS'] = '1'
    import torch
    from controlled import assembly
    from controlled.measure import Protocol, capture, interleaved, paired_ratio, summarize

    return torch, Protocol, capture, interleaved, paired_ratio, summarize, assembly


def matrix(torch, rows, cols, dtype, guard=False, device='cuda'):
    ld = (cols + 7) // 8 * 8
    offset = GUARD if guard else 0
    storage = (
        torch.full(
            (offset + rows * ld + (GUARD if guard else 0),), CANARY, dtype=dtype, device=device
        )
        if guard
        else torch.empty((rows * ld,), dtype=dtype, device=device)
    )
    return storage, storage[offset : offset + rows * ld].as_strided((rows, cols), (ld, 1)), ld


def case(torch, sh):
    m, n, k = sh
    sa, a, lda = matrix(torch, m, k, torch.float16)
    sb, b, ldb = matrix(torch, k, n, torch.float16)
    sc, c, ldc = matrix(torch, m, n, torch.float32, True)
    a.uniform_(-1, 1)
    b.uniform_(-1, 1)
    return {
        'shape': sh,
        'a': a,
        'b': b,
        'out': c,
        'a_storage': sa,
        'b_storage': sb,
        'storage': sc,
        'strides': {'lda': lda, 'ldb': ldb, 'ldc': ldc},
    }


def canary(torch, c):
    m, n, _ = c['shape']
    ld = c['strides']['ldc']
    physical = c['storage'][GUARD : GUARD + m * ld].view(m, ld)
    return bool(
        (c['storage'][:GUARD] == CANARY).all()
        and (c['storage'][-GUARD:] == CANARY).all()
        and (n == ld or (physical[:, n:] == CANARY).all())
    )


def cpu_fixtures():
    """Exercise padded storage/canary and stale-output regressions without CUDA."""
    # Four CTAs may be flattened or arranged 2x2. Only the latter matches
    # the common raw launch contract for this rectangular-tail fixture.
    launch = {
        'grid': [2, 2, 1],
        'block': [128, 1, 1],
        'static_shared_bytes': 32784,
        'dynamic_shared_bytes': 0,
    }
    for backend in ('cuda', 'cute', 'gluon'):
        validate_raw_launches([launch], backend=backend, shape=(65, 67, 35))
        try:
            validate_raw_launches(
                [{**launch, 'grid': [4, 1, 1]}], backend=backend, shape=(65, 67, 35)
            )
        except RuntimeError:
            pass
        else:
            raise AssertionError(f'{backend} fixture must reject a flattened grid')
    try:
        import torch
    except ModuleNotFoundError:
        # A synthetic storage model still verifies the address arithmetic in a
        # CPU-only lint environment where PyTorch is deliberately absent.
        rows, cols, ld = 3, 5, 8
        storage = [CANARY] * (GUARD + rows * ld + GUARD)
        assert all(storage[i] == CANARY for i in range(GUARD))
        assert all(
            storage[GUARD + row * ld + col] == CANARY
            for row in range(rows)
            for col in range(cols, ld)
        )
        storage[GUARD + cols] = 0
        assert storage[GUARD + cols] != CANARY
        assert (
            validate_raw_launches(
                [
                    {
                        'grid': [1, 1, 1],
                        'block': [128, 1, 1],
                        'static_shared_bytes': 0,
                        'dynamic_shared_bytes': 32784,
                    }
                ]
            )[0]['total_shared_bytes']
            == 32784
        )
        try:
            validate_raw_launches(
                [
                    {
                        'grid': [1, 1, 1],
                        'block': [128, 1, 1],
                        'static_shared_bytes': 0,
                        'dynamic_shared_bytes': 1,
                    }
                ]
            )
        except RuntimeError:
            return
        raise AssertionError('fixture must reject incorrect dynamic shared memory')
    storage, out, ld = matrix(torch, 3, 5, torch.float32, True, device='cpu')
    fixture = {'shape': (3, 5, 1), 'storage': storage, 'strides': {'ldc': ld}}
    assert ld == 8 and canary(torch, fixture)
    out.fill_(float('nan'))
    out[:2].zero_()
    assert bool(torch.isnan(out[2]).all()), 'fixture must catch a missing C row'
    storage[GUARD + 5] = 0
    assert not canary(torch, fixture), 'fixture must catch row-padding overwrite'


def validate_raw_launches(kernel_launches, *, backend=None, shape=None):
    """Validate every captured raw-kernel node, counting static + dynamic SMEM."""
    launches = []
    expected_grid = None
    if shape is not None:
        m, n, _ = shape
        gm, gn = (m + 63) // 64, (n + 63) // 64
        expected_grid = [gn, gm, 1]
    for k in kernel_launches:
        actual = {
            'grid': list(k['grid']),
            'block_threads': k['block'][0] * k['block'][1] * k['block'][2],
            'static_shared_bytes': int(k['static_shared_bytes']),
            'dynamic_shared_bytes': int(k['dynamic_shared_bytes']),
        }
        actual['total_shared_bytes'] = (
            actual['static_shared_bytes'] + actual['dynamic_shared_bytes']
        )
        if (
            list(k['block']) != [128, 1, 1]
            or actual['total_shared_bytes'] != 32784
            or actual['grid'][0] < 1
            or actual['grid'][1] < 1
            or actual['grid'][2] != 1
            or (expected_grid is not None and actual['grid'] != expected_grid)
        ):
            raise RuntimeError(
                f'{backend or "raw"} matched emitted resources/grid mismatch: {actual}'
            )
        launches.append(actual)
    if not launches:
        raise RuntimeError('No captured raw kernel launches')
    return launches


def ref(torch, c):
    if max(c['shape']) <= 256:
        return (c['a'].cpu().double() @ c['b'].cpu().double()).float().cuda()
    return c['a'].float() @ c['b'].float()


def torch_current_stream(tensor):
    """Convert PyTorch's *current* stream to the CuTe driver handle lazily."""
    import torch
    from cuda.bindings import driver as cuda

    return cuda.CUstream(torch.cuda.current_stream(tensor.device).cuda_stream)


def prepare(name, c, triton_config=None, *, compile_dir=None):
    a, b, o = c['a'], c['b'], c['out']
    if name == 'cuda':
        from advanced import cuda_gemm as x

        r = x.prepare(a, b, o)
        return r, {
            'requested': {
                'bm': 64,
                'bn': 64,
                'bk': 64,
                'threads': 128,
                'warps': 4,
                'stages': 2,
                'smem_bytes': 32784,
                'swizzle_bytes': 128,
            },
            'assembly_path': str(r.assembly_path),
            'resources': r.resources(),
        }
    if name in ('cute', 'cute_vendor'):
        x = __import__(
            'advanced.' + ('cute_gemm' if name == 'cute' else 'cute_vendor'),
            fromlist=['prepare_runner'],
        )
        q = x.prepare_runner(a, b, o, compile_dir=compile_dir)
        # Obtain the current stream at call time: CUDA graph capture installs a
        # capture stream, so CUstream(0) is not a valid launch stream here.
        return lambda: q(torch_current_stream(a)), {
            'requested': asdict(x.COMMON_CONFIG),
            'compiled': q.compiled,
            'module': x,
            'execution_contract': getattr(q, 'execution_contract', {}),
        }
    if name == 'gluon':
        from advanced import gluon_gemm as x

        return x.prepare_runner(a, b, o), {'requested': asdict(x.COMMON_CONFIG), 'module': x}
    from advanced import triton_gemm as x

    mode = name.removeprefix('triton_')
    return x.prepare_runner(a, b, o, mode=mode, config=triton_config or x.COMMON_CONFIG), {
        'requested': asdict(triton_config or x.COMMON_CONFIG),
        'module': x,
        'mode': mode,
        'config': triton_config or x.COMMON_CONFIG,
    }


def variants(args):
    """Expand automatic-layout requests; raw backends remain fixed-policy."""
    result = []
    for name in args.selected_configs:
        if not name.startswith('triton_'):
            result.append((name, name, None))
            continue
        from advanced.triton_gemm import GemmConfig

        mode = name.removeprefix('triton_')
        for stages in args.triton_stages:
            for group_m in args.triton_group_m:
                cfg = GemmConfig(
                    num_stages=stages,
                    group_m=group_m,
                    warp_specialize=args.triton_warp_specialize,
                    alignment_proof=args.triton_alignment_proof,
                )
                label = f'triton_{mode}_s{stages}_g{group_m}_ws{int(cfg.warp_specialize)}_a{int(cfg.alignment_proof)}'
                result.append((label, name, cfg))
    return result


def export(name, meta, dst, assembly):
    dst.mkdir(parents=True, exist_ok=True)
    try:
        if name == 'cuda':
            from common.asm import so_asm

            listing = so_asm(meta['assembly_path'])
            entry, ptx = assembly.ptx_entry(listing['ptx'], ('advanced_tma_wgmma', 'gemm_kernel'))
            (dst / 'kernel.ptx').write_text(ptx)
            (dst / 'kernel.sass').write_text(assembly.sass_entry(listing['sass'], entry))
            return {
                'status': 'exported',
                'entry': entry,
                'ptx': str(dst / 'kernel.ptx'),
                'sass': str(dst / 'kernel.sass'),
            }
        if name in ('cute', 'cute_vendor'):
            data = assembly.dump_cute(meta['compiled'], dst)
            # controlled.dump_cute intentionally returns resources only; retain
            # the exact generated PTX path for this harness's entry guard.
            return {**data, 'ptx': str(dst / 'kernel.ptx'), 'sass': str(dst / 'kernel.sass')}
        if name == 'gluon':
            compiled = meta['module'].LAST_COMPILED
        else:
            compiled = meta['module'].LAST_COMPILED[(meta['mode'], meta['config'])]
        resources = assembly.dump_triton(compiled, dst)
        return {
            **resources,
            'artifacts': {
                suffix: str(dst / f'kernel.{suffix}')
                for suffix in ('ttir', 'ttgir', 'llir', 'ptx', 'sass', 'cubin')
                if (dst / f'kernel.{suffix}').exists()
            },
            'compiler_resource_metadata': {
                key: getattr(compiled.metadata, key, None)
                for key in ('arch', 'num_warps', 'num_stages', 'shared')
            },
        }
    except Exception as exc:  # noqa: BLE001 - preserve arbitrary backend export failures as data
        return {
            'status': 'export_failure',
            'exception_type': type(exc).__name__,
            'message': str(exc),
        }


def guard(name, exported, meta, assembly):
    ptx = exported.get('ptx') or (exported.get('artifacts') or {}).get('ptx')
    if not ptx or not Path(ptx).is_file():
        return {'status': 'not_checked', 'reason': 'PTX unavailable'}
    text = Path(ptx).read_text(errors='replace')
    f = assembly.static_features(text)
    checks = {'tma': f['tma_copy'] >= 2, 'wgmma': f['wgmma'] >= 4}
    if name in RAW:
        try:
            # Do not count a whole module.  Generated DSL symbols are not
            # stable, so select exactly one entry by its emitted WGMMA body.
            entries = re.split(r'(?=(?:\.visible\s+)?\.entry\s)', text)
            matches = [x for x in entries if 'wgmma.mma_async' in x]
            if len(matches) != 1:
                raise ValueError(f'expected one WGMMA entry, found {len(matches)}')
            body = matches[0]
            checks.update(
                exact_function_entry=True,
                entry_tma=body.count('cp.async.bulk.tensor') >= 2,
                entry_wgmma_m64n64k16=(body.count('wgmma.mma_async') >= 4 and 'm64n64k16' in body),
            )
        except (ValueError, KeyError) as exc:
            checks.update(exact_function_entry=False, entry_error=str(exc))
        req = meta['requested']
        checks.update(
            request_threads=req.get('threads', 128) == 128,
            request_stages=req.get('num_stages', req.get('stages')) == 2,
            request_sw128=req.get('swizzle_bytes', 128) == 128,
        )
    return {
        'status': ('passed' if all(v for v in checks.values() if isinstance(v, bool)) else 'failed')
        if name in RAW
        else 'observed',
        'features': f,
        'checks': checks,
    }


def correct(torch, r, c, reference):
    c['out'].fill_(float('nan'))
    r()
    torch.cuda.current_stream().synchronize()
    torch.testing.assert_close(c['out'], reference, rtol=2e-3, atol=2e-3)
    if not canary(torch, c):
        raise AssertionError('C prefix/suffix/row-padding canary changed')
    return {
        'status': 'passed',
        'reference': 'CPU FP64 small or GPU FP32 large',
        'rtol': 2e-3,
        'atol': 2e-3,
        'max_abs_error': float((c['out'] - reference).abs().max()),
        'logical_c_poisoned_nan_before_run': True,
        'c_canaries_intact': True,
    }


def run(a):
    # Timing gate occurs before torch / CUDA initialisation.
    preflight = None
    if a.mode == 'benchmark':
        from controlled.measure import Protocol, idle_preflight

        preflight = idle_preflight(
            a.physical_gpu,
            Protocol(rounds=a.rounds, trials_per_round=a.trials),
            a.allow_contended,
            a.idle_resident_pids,
        )
    torch, Protocol, capture, interleaved, paired_ratio, summarize, assembly = imports(a)
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable; refusing to fabricate GPU results')
    if torch.cuda.device_count() != 1:
        raise RuntimeError('require exactly one visible physical GPU')
    if torch.cuda.get_device_capability()[0] != 9:
        raise RuntimeError('require H100-class SM90')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_num_threads(1)
    torch.manual_seed(Protocol().seed)
    torch.set_float32_matmul_precision('highest')
    if hasattr(torch.backends.cuda.matmul, 'allow_fp16_reduced_precision_reduction'):
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    torch.cuda.set_per_process_memory_fraction(a.memory_fraction)
    runid = a.run_id or datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')
    ad = NLOGVI / '.artifacts' / 'advanced' / runid
    output = HERE / 'results' / f'{runid}.json' if a.mode == 'benchmark' else ad / 'prepare.json'
    if output.exists() or (ad / 'prepare.json').exists():
        raise FileExistsError(f'Run {runid!r} already exists; choose a fresh run-id')
    try:
        import triton

        tv = triton.__version__
    except ModuleNotFoundError:
        tv = None
    result = {
        'status': 'running_preparation' if a.mode == 'prepare' else 'running',
        'mode': a.mode,
        'allow_contended': a.allow_contended,
        'run_id': runid,
        'physical_gpu': a.physical_gpu,
        'visible_devices': os.environ['CUDA_VISIBLE_DEVICES'],
        'memory_fraction': a.memory_fraction,
        'source_sha256': sources(),
        'git_revision': revision(),
        'versions': {
            'python': sys.version,
            'platform': platform.platform(),
            'torch': torch.__version__,
            'triton': tv,
            'cutlass_dsl': importlib.metadata.version('nvidia-cutlass-dsl'),
            'tilelang': importlib.metadata.version('tilelang'),
            'cuda_runtime_build': torch.version.cuda,
            'device_name': torch.cuda.get_device_name(),
            'compute_capability': list(torch.cuda.get_device_capability()),
        },
        'preflight': preflight,
        'protocol': asdict(Protocol(rounds=a.rounds, trials_per_round=a.trials)),
        'timing_scope': {
            'primary_kernel_comparison': 'cuda_graph',
            'cuda_graph': 'captured kernel replay / calls_per_graph; excludes per-call host tensor-map encoding',
            'cuda_events': 'ordinary dispatch interval; may include CPU launch gaps and tensor-map encoding in CuTe/Gluon/Triton TMA',
        },
        'requests': {
            'raw': {
                'bm': 64,
                'bn': 64,
                'bk': 64,
                'threads': 128,
                'warps': 4,
                'stages': 2,
                'shared_bytes': 32784,
                'swizzle_bytes': 128,
                'tma_loads_per_stage': 2,
                'wgmma': '4xm64n64k16',
                'wait_group': 0,
                'c_store': 'scalar',
            }
        },
        'cases': [],
        'measurements': [],
    }
    protocol = Protocol(rounds=a.rounds, trials_per_round=a.trials)
    write_json(ad / 'prepare.json', result)
    a._owns_diagnostic = True
    stop_session = False
    for sh in a.shapes or (CHECK_SHAPES if a.mode == 'prepare' else BENCH_SHAPES):
        a._active_shape = sh
        c = case(torch, sh)
        reference = ref(torch, c)
        block = {'shape': list(sh), 'strides': c['strides'], 'backends': {}}
        prepared = {}
        for label, name, triton_config in variants(a):
            a._active_backend = label
            phase = 'prepare_or_jit'
            try:
                r, meta = prepare(
                    name,
                    c,
                    triton_config,
                    compile_dir=ad / ('x'.join(map(str, sh))) / label / 'compile',
                )
                r()
                torch.cuda.current_stream().synchronize()  # compile/warmup outside timing
                phase = 'correctness'
                chk = correct(torch, r, c, reference)
                ex = export(name, meta, ad / ('x'.join(map(str, sh))) / label, assembly)
                gd = guard(name, ex, meta, assembly)
                phase = 'emission_contract'
                if name in RAW and gd['status'] != 'passed':
                    raise RuntimeError('raw PTX contract check failed: ' + str(gd))
                execution = meta.get('execution_contract', {})
                operations = execution.get('expected_operations_per_call', 1)
                graph, cap = capture(
                    r, protocol, expected_kernel_calls=1 if operations == 1 else None
                )
                if operations != 1:
                    expected = operations * protocol.calls_per_graph
                    # The logical rectangle copy may lower to a copy kernel
                    # or a device memcpy node. Preserve the actual node types.
                    if cap['nodes'] != expected or any(t not in (0, 1) for t in cap['node_types']):
                        raise RuntimeError(f'Unexpected staged vendor work: {cap}')
                if name in RAW:
                    gd['actual_launches'] = validate_raw_launches(
                        cap['kernel_launches'], backend=name, shape=sh
                    )
                chk['graph_replay'] = correct(torch, graph.replay, c, reference)
                prepared[label] = r
                block['backends'][label] = {
                    'status': 'prepared',
                    'family': 'matched_raw'
                    if name in RAW
                    else (
                        execution.get('family', 'vendor_reference')
                        if name == 'cute_vendor'
                        else 'automatic_layout'
                    ),
                    'execution_contract': execution,
                    'correctness': chk,
                    'requests': meta['requested'],
                    'emitted_resources': meta.get('resources'),
                    'assembly': ex,
                    'guard_checks': gd,
                    'capture': cap,
                    '_graph': graph,
                }
            except Exception as exc:
                # Never call this an unsupported capability: this is only an observed failure.
                block['backends'][label] = {
                    'status': 'observed_failure',
                    'phase': phase,
                    'skipped_case': (phase == 'prepare_or_jit' and name not in RAW),
                    'exception_type': type(exc).__name__,
                    'message': str(exc),
                }
                # A lowering/warp-specialization failure is recorded as observed
                # and skipped.  It never silently falls back to another kernel.
                if phase == 'prepare_or_jit' and name not in RAW:
                    continue
                if name in RAW:
                    result['status'] = 'failed_raw_backend'
                result['cases'].append(block)
                write_json(ad / 'prepare.json', result)
                raise RuntimeError(f'{name} failure for {sh}: {exc}') from exc
        # Library controls have the same padded, caller-owned FP32 C view.
        # They are explicitly separate from matched raw and automatic layouts.
        from controlled.runners import LibraryBound

        for compiled in (False, True):
            a._active_backend = 'torch_compiled' if compiled else 'torch_eager'
            control = LibraryBound(c['a'], c['b'], c['out'], compiled=compiled)
            control_name = control.name
            control_check = correct(torch, control, c, reference)
            graph, cap = capture(control, protocol, expected_kernel_calls=None)
            control_check['graph_replay'] = correct(torch, graph.replay, c, reference)
            prepared[control_name] = control
            block['backends'][control_name] = {
                'status': 'prepared',
                'family': 'library_control',
                'correctness': {**control_check, 'preallocated_padded_fp32_c': True},
                'capture': cap,
                '_graph': graph,
            }
        if a.mode == 'benchmark' and prepared:
            for method in a.timing_methods:
                for name, r in prepared.items():
                    c['out'].fill_(float('nan'))
                    target = (
                        block['backends'][name]['_graph'].replay if method == 'cuda_graph' else r
                    )
                    target()
                    torch.cuda.current_stream().synchronize()
                    torch.testing.assert_close(c['out'], reference, rtol=2e-3, atol=2e-3)
                    if not canary(torch, c):
                        raise AssertionError('C canary changed during replay')
                targets = {
                    n: (block['backends'][n]['_graph'] if method == 'cuda_graph' else r)
                    for n, r in prepared.items()
                }
                obs, snaps = interleaved(
                    targets,
                    protocol,
                    a.physical_gpu,
                    timing_method=method,
                    idle_resident_pids=a.idle_resident_pids,
                    allow_contended=a.allow_contended,
                )
                names = list(prepared)
                complete = len(snaps) == 2 * protocol.rounds and all(
                    {x['round'] for x in obs if x['implementation'] == name}
                    == set(range(protocol.rounds))
                    for name in names
                )
                quiet = all(s['idle_resident_check']['eligible'] for s in snaps)
                timing_status = 'complete' if complete else 'stopped_gpu_became_occupied'
                block.setdefault('measurements', {})[method] = {
                    'status': timing_status,
                    'complete_block': complete,
                    'quiet_block': quiet,
                    'observations': obs,
                    'snapshots': snaps,
                    'summary': summarize(obs) if complete else [],
                    'paired_ratios': {n: paired_ratio(obs, names[0], n) for n in names[1:]}
                    if complete
                    else {},
                }
                classification = (
                    'contended_diagnostic'
                    if a.allow_contended or not quiet
                    else (preflight or {}).get('classification', 'not_timed')
                )
                for item in block['measurements'][method]['summary']:
                    quiet_validations = [
                        {
                            'classification': classification,
                            'complete_block': bool(snapshot['idle_resident_check']['eligible']),
                            'phase': snapshot['phase'],
                            'round': snapshot['round'],
                        }
                        for snapshot in snaps
                    ]
                    result['measurements'].append(
                        {
                            'shape': list(sh),
                            'config': item['implementation'],
                            'family': block['backends'][item['implementation']].get(
                                'family', 'library_control'
                            ),
                            'precision': 'fp16_inputs_fp32_accumulator_output',
                            'timing_method': method,
                            'classification': classification,
                            'validity': 'diagnostic'
                            if classification == 'contended_diagnostic'
                            else 'eligible',
                            'complete_block': True,
                            'quiet_block': quiet,
                            'quiet_validations': quiet_validations,
                            'summary': item,
                        }
                    )
                if not complete:
                    stop_session = True
                    break
        for value in block['backends'].values():
            value.pop('_graph', None)
        result['cases'].append(block)
        write_json(ad / 'prepare.json', result)
        if stop_session:
            result['status'] = 'stopped_gpu_became_occupied'
            break
    if result['status'] != 'stopped_gpu_became_occupied':
        result['status'] = 'prepared' if a.mode == 'prepare' else 'completed'
    write_json(
        (HERE / 'results' / f'{runid}.json') if a.mode == 'benchmark' else ad / 'prepare.json',
        result,
    )
    return 0


def main(argv=None):
    a = arguments(argv)
    if a.self_test:
        cpu_fixtures()
        return 0
    if a.run_id is None:
        a.run_id = datetime.now(UTC).strftime('%Y%m%dT%H%M%S%fZ')
    a._owns_diagnostic = False
    with flock():
        try:
            return run(a)
        except Exception as exc:
            # Only update a diagnostic created by this invocation. In
            # particular, a rejected duplicate run-id must preserve old data.
            if a._owns_diagnostic:
                path = NLOGVI / '.artifacts' / 'advanced' / a.run_id / 'prepare.json'
                data = json.loads(path.read_text())
                if data['status'].startswith('running'):
                    data['status'] = 'failed'
                data['failure'] = {
                    'exception_type': type(exc).__name__,
                    'message': str(exc),
                    'shape': getattr(a, '_active_shape', None),
                    'backend': getattr(a, '_active_backend', None),
                }
                write_json(path, data)
            raise


if __name__ == '__main__':
    raise SystemExit(main())
