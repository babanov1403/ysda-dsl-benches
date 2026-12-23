"""Wait for a sustained idle H100 window, then run/resume controlled GEMMs.

This process uses only nvidia-smi while waiting. It never signals another
user's process. State/logs are ignored artifacts; benchmark data is written
by run.py. --launch is required to actually start a benchmark.
"""

from __future__ import annotations

import argparse
import csv
import fcntl
import hashlib
import io
import json
import os
import signal
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
STATE = HERE.parent / '.artifacts/controlled/watch'
STOP_REQUESTED = False
PARENT_GUARD = '''
import ctypes, os, signal, sys
libc = ctypes.CDLL(None, use_errno=True)
if libc.prctl(1, signal.SIGTERM, 0, 0, 0) != 0:
    raise OSError(ctypes.get_errno(), 'Cannot set parent-death signal')
if os.getppid() != int(sys.argv[1]):
    os.kill(os.getpid(), signal.SIGTERM)
os.execv(sys.argv[2], sys.argv[2:])
'''


def request_stop(signum, frame):
    global STOP_REQUESTED
    STOP_REQUESTED = True


def now():
    return datetime.now(UTC).isoformat()


def pause(seconds):
    deadline = time.monotonic() + seconds
    while not STOP_REQUESTED and (left := deadline - time.monotonic()) > 0:
        time.sleep(min(1.0, left))


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(data, indent=2))
    temp.replace(path)


def number(text):
    try:
        return int(float(text.strip()))
    except ValueError:
        return None


def query(args):
    return subprocess.check_output(args, text=True, timeout=15)


def sample(gpus):
    fields = (
        'index',
        'uuid',
        'utilization.gpu',
        'utilization.memory',
        'memory.used',
        'memory.total',
        'power.draw',
        'temperature.gpu',
    )
    rows = csv.reader(
        io.StringIO(
            query(
                [
                    'nvidia-smi',
                    '--query-gpu=' + ','.join(fields),
                    '--format=csv,noheader,nounits',
                    '-i',
                    ','.join(map(str, gpus)),
                ]
            )
        )
    )
    devices = {}
    for row in rows:
        raw = dict(zip(fields, map(str.strip, row)))
        index = int(raw['index'])
        devices[index] = {
            'uuid': raw['uuid'],
            'gpu_util': number(raw['utilization.gpu']),
            'memory_util': number(raw['utilization.memory']),
            'used_mib': number(raw['memory.used']),
            'total_mib': number(raw['memory.total']),
            'power_watts': raw['power.draw'],
            'temperature_c': number(raw['temperature.gpu']),
            'pids': [],
        }
    apps = csv.reader(
        io.StringIO(
            query(
                [
                    'nvidia-smi',
                    '--query-compute-apps=gpu_uuid,pid',
                    '--format=csv,noheader,nounits',
                ]
            )
        )
    )
    by_uuid = {d['uuid']: d for d in devices.values()}
    for row in apps:
        if len(row) == 2 and row[0].strip() in by_uuid:
            by_uuid[row[0].strip()]['pids'].append(int(row[1]))
    for d in devices.values():
        d['pids'].sort()
    return devices


def process_activity(gpu):
    """Public per-process utilization; unavailable counters remain unknown."""
    result = {}
    for line in query(['nvidia-smi', 'pmon', '-i', str(gpu), '-s', 'um', '-c', '1']).splitlines():
        cols = line.split()
        if len(cols) >= 5 and cols[0].isdigit() and cols[1].isdigit():
            result[int(cols[1])] = {'sm': number(cols[3]), 'memory': number(cols[4])}
    return result


def quiet(device, threshold, headroom):
    return (
        device['gpu_util'] is not None
        and device['gpu_util'] <= threshold
        and device['memory_util'] is not None
        and device['memory_util'] <= threshold
        and device['used_mib'] is not None
        and device['total_mib'] is not None
        and device['total_mib'] - device['used_mib'] >= headroom
    )


def launch_armed():
    """The supervisor is armed only after a fully transferred code review."""
    manifest = STATE / 'READY.json'
    if not manifest.exists():
        return False
    hashes = json.loads(manifest.read_text())['source_sha256']
    for name, expected in hashes.items():
        if Path(name).name != name or Path(name).suffix not in ('.py', '.cu'):
            raise ValueError('Unexpected source path in arming manifest')
        if hashlib.sha256((HERE / name).read_bytes()).hexdigest() != expected:
            raise ValueError('Source changed after watcher was armed: ' + name)
    return True


def update_window(previous, device, tick, args):
    if not quiet(device, args.threshold, args.headroom_mib):
        return None
    if (
        previous is None
        or tick - previous['last_tick'] > args.max_sample_gap
        or previous['pids'] != device['pids']
        or abs(previous['initial_used_mib'] - device['used_mib']) > 64
    ):
        return {
            'since': now(),
            'first_tick': tick,
            'last_tick': tick,
            'samples': 1,
            'pids': device['pids'],
            'initial_used_mib': device['used_mib'],
            'stable_seconds': 0.0,
        }
    result = dict(previous)
    result['last_tick'] = tick
    result['samples'] += 1
    result['stable_seconds'] = tick - result['first_tick']
    return result


def stop_own_child(child):
    if child.poll() is not None:
        return
    # start_new_session=True below guarantees this is our own child group.
    os.killpg(child.pid, signal.SIGTERM)
    try:
        child.wait(timeout=20)
    except subprocess.TimeoutExpired:
        os.killpg(child.pid, signal.SIGKILL)
        child.wait(timeout=5)


def launch_and_watch(gpu, baseline, args, state, resume_path):
    run_id = datetime.now(UTC).strftime('auto_%Y%m%dT%H%M%SZ') + f'_gpu{gpu}'
    result = HERE / 'results' / f'benchmark_{run_id}.json'
    command = [
        sys.executable,
        '-u',
        str(HERE / 'run.py'),
        '--mode',
        'benchmark',
        '--physical-gpu',
        str(gpu),
        '--run-id',
        run_id,
        '--idle-threshold-percent',
        str(args.threshold),
        '--memory-fraction',
        '0.025',
        '--timing-methods',
        *args.timing_methods,
    ]
    if not args.refresh_preparation:
        command += ['--prepared-checks', str(args.prepared_checks)]
    if baseline:
        command += ['--idle-resident-pids', *map(str, baseline)]
    if resume_path:
        command += ['--resume-from', str(resume_path)]
    env = os.environ.copy()
    env.update(
        CUDA_VISIBLE_DEVICES=str(gpu),
        CUDA_HOME=args.cuda_home,
        MAX_JOBS='1',
        TORCH_CUDA_ARCH_LIST='9.0a',
    )
    # uv is not required for this already-synced venv; provide its Ninja PATH.
    env['PATH'] = str(Path(sys.executable).parent) + ':' + env.get('PATH', '')
    log_path = STATE / f'{run_id}.log'
    with log_path.open('w') as log:
        # Set Linux PR_SET_PDEATHSIG in the child before exec, without the
        # thread-safety hazards of a Python preexec_fn after fork.
        guarded = [sys.executable, '-c', PARENT_GUARD, str(os.getpid()), *command]
        child = subprocess.Popen(
            guarded,
            cwd=ROOT,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        state.update(
            phase='running_benchmark',
            benchmark_pid=child.pid,
            benchmark_gpu=gpu,
            latest_result=str(result),
            latest_log=str(log_path),
        )
        state['attempts'].append(
            {
                'run_id': run_id,
                'gpu': gpu,
                'started': now(),
                'result': str(result),
                'idle_resident_pids': baseline,
            }
        )
        write_json(STATE / 'status.json', state)
        cause = None
        previous = json.loads(resume_path.read_text()) if resume_path else {}
        last_clean_blocks = sum(
            bool(row.get('complete_block'))
            and row.get('classification')
            in {'unoccupied_quiet_window', 'quiet_window_with_idle_residents'}
            for row in previous.get('measurements', [])
        )
        try:
            while child.poll() is None:
                pause(args.interval)
                if STOP_REQUESTED or (STATE / 'STOP').exists():
                    cause = 'stop_requested'
                elif time.time() >= state['deadline_epoch']:
                    cause = 'deadline_reached'
                else:
                    devices = sample([gpu])
                    device = devices[gpu]
                    foreign = set(device['pids']) - {child.pid, os.getpid()}
                    new_pids = foreign - set(baseline)
                    activity = process_activity(gpu) if foreign else {}
                    busy_pids = [
                        p
                        for p in foreign
                        if any(
                            (activity.get(p, {}).get(k) or 0) > args.threshold
                            for k in ('sm', 'memory')
                        )
                    ]
                    state['last_sample'] = {str(gpu): device}
                    if new_pids or busy_pids:
                        cause = 'foreign_activity_returned'
                        state['interruption'] = {
                            'new_pids': sorted(new_pids),
                            'active_pids': busy_pids,
                            'time': now(),
                        }
                state['heartbeat'] = now()
                write_json(STATE / 'status.json', state)
                if cause:
                    stop_own_child(child)
                    break
                if result.exists():
                    last_clean_blocks = len(json.loads(result.read_text()).get('measurements', []))
        except (OSError, ValueError, KeyError, subprocess.SubprocessError) as exc:
            stop_own_child(child)
            cause = 'watchdog_query_failed'
            state['monitor_error'] = type(exc).__name__
        code = child.wait()
    state['attempts'][-1].update(finished=now(), returncode=code, interruption=cause)
    state.pop('benchmark_pid', None)
    if cause in ('stop_requested', 'deadline_reached'):
        return cause, result
    data = json.loads(result.read_text()) if result.exists() else {}
    if cause:
        # A foreign workload may have started between polling instants. Keep
        # raw observations but conservatively invalidate newly published
        # blocks from that interval. Resume repeats those blocks.
        for row in data.get('measurements', [])[last_clean_blocks:]:
            row.update(
                complete_block=False,
                classification='contended_diagnostic',
                watchdog_invalidated=True,
            )
        if data:
            data.update(
                status='stopped_gpu_became_occupied',
                watchdog_interruption={
                    'cause': cause,
                    'time': now(),
                    'last_clean_blocks': last_clean_blocks,
                },
            )
            write_json(result, data)
        return 'retry_when_idle', result if result.exists() else resume_path
    if code == 0 and data.get('status') == 'completed':
        return 'completed', result
    if cause or data.get('status') in ('stopped_gpu_became_occupied', 'stopped_on_signal'):
        return 'retry_when_idle', result if result.exists() else resume_path
    # A quiet-window preflight can race with a new workload before output is
    # created. It is safe to wait again, rather than rerun against that work.
    tail = log_path.read_text(errors='replace')[-4000:]
    if 'GPU is active' in tail or 'idle preflight' in tail.lower():
        return 'retry_when_idle', result if result.exists() else resume_path
    state['failure'] = {
        'returncode': code,
        'result_status': data.get('status'),
        'log_path': str(log_path),
    }
    return 'benchmark_failed', result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpus', nargs='+', type=int, default=[1, 0])
    parser.add_argument('--interval', type=float, default=120.0)
    parser.add_argument('--stable-seconds', type=float, default=600.0)
    parser.add_argument('--max-sample-gap', type=float, default=180.0)
    parser.add_argument('--threshold', type=int, default=0)
    parser.add_argument('--headroom-mib', type=int, default=4096)
    parser.add_argument('--max-hours', type=float, default=24.0)
    parser.add_argument('--prepared-checks', type=Path, required=True)
    parser.add_argument(
        '--refresh-preparation',
        action='store_true',
        help='Run full correctness/codegen checks in the idle window before timing',
    )
    parser.add_argument(
        '--timing-methods',
        nargs='+',
        choices=('cuda_events', 'cuda_graph'),
        default=['cuda_events', 'cuda_graph'],
    )
    parser.add_argument('--cuda-home', default='/usr/local/cuda-13.0')
    parser.add_argument('--launch', action='store_true')
    parser.add_argument('--once', action='store_true')
    args = parser.parse_args()
    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGHUP, request_stop)
    if args.once and args.launch:
        parser.error('--once cannot launch work')
    if min(args.interval, args.stable_seconds, args.max_hours) <= 0:
        parser.error('Intervals must be positive')
    if not args.prepared_checks.is_file():
        parser.error('Prepared checks file is missing')
    STATE.mkdir(parents=True, exist_ok=True)
    with (STATE / 'controller.lock').open('w') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit('A watcher is already running') from None
        state = {
            'phase': 'waiting',
            'pid': os.getpid(),
            'started': now(),
            'heartbeat': now(),
            'deadline_epoch': time.time() + args.max_hours * 3600,
            'gpus': args.gpus,
            'stable_seconds_required': args.stable_seconds,
            'sample_interval_seconds': args.interval,
            'threshold_percent': args.threshold,
            'minimum_free_mib': args.headroom_mib,
            'launch_enabled': args.launch,
            'attempts': [],
            'completed_result': None,
            'preparation_mode': (
                'fresh_before_timing' if args.refresh_preparation else 'reuse_validated_snapshot'
            ),
        }
        windows = {g: None for g in args.gpus}
        resume = {g: None for g in args.gpus}
        last_log = 0.0
        errors = 0
        while time.time() < state['deadline_epoch']:
            if STOP_REQUESTED or (STATE / 'STOP').exists():
                state['phase'] = 'stop_requested'
                break
            try:
                devices = sample(args.gpus)
                tick = time.monotonic()
                for gpu in args.gpus:
                    windows[gpu] = update_window(windows[gpu], devices[gpu], tick, args)
                state.update(heartbeat=now(), last_sample=devices, idle_windows=windows)
                errors = 0
                ready = [
                    g
                    for g in args.gpus
                    if windows[g] is not None
                    and windows[g]['stable_seconds'] >= args.stable_seconds
                ]
                armed = args.launch and launch_armed()
                state['launch_armed'] = armed
                if ready and armed:
                    gpu = ready[0]
                    state['stable_idle_evidence'] = dict(windows[gpu])
                    phase, result = launch_and_watch(
                        gpu, windows[gpu]['pids'], args, state, resume[gpu]
                    )
                    state['phase'] = phase
                    if phase == 'completed':
                        state['completed_result'] = str(result)
                        break
                    if phase != 'retry_when_idle':
                        break
                    resume[gpu] = result
                    windows = {g: None for g in args.gpus}
                    state['phase'] = 'waiting'
                write_json(STATE / 'status.json', state)
                if tick - last_log >= 60 or args.once:
                    print(
                        json.dumps(
                            {
                                'heartbeat': now(),
                                'phase': state['phase'],
                                'devices': devices,
                                'ready': ready,
                            }
                        ),
                        flush=True,
                    )
                    last_log = tick
                if args.once:
                    state['phase'] = 'one_sample_only'
                    break
            except (OSError, ValueError, KeyError, subprocess.SubprocessError) as exc:
                errors += 1
                windows = {g: None for g in args.gpus}
                state.update(
                    heartbeat=now(),
                    phase='waiting_after_query_error',
                    query_error=type(exc).__name__,
                )
                write_json(STATE / 'status.json', state)
                if errors >= 5:
                    state['phase'] = 'monitor_failed'
                    break
            pause(args.interval)
        else:
            state['phase'] = 'deadline_reached'
        state['finished'] = now()
        write_json(STATE / 'status.json', state)
        print(
            json.dumps({'phase': state['phase'], 'result': state.get('completed_result')}),
            flush=True,
        )


if __name__ == '__main__':
    main()
