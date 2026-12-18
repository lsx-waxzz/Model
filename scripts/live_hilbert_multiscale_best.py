"""Publish completed search groups while the immutable training scheduler runs.

Uses atomic training summaries to select winners and queues their tests through
the frozen worker. Can attach without restarting any training process.
"""
import argparse
import csv
import fcntl
import io
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time


def atomic_text(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Unique temporary names also avoid collisions with the original scheduler
    # when it eventually publishes its final reports.
    fd, temporary = tempfile.mkstemp(prefix='.' + path.name + '.', dir=path.parent)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def save_json(path, value):
    atomic_text(path, json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')


class Reporter:
    def __init__(self, root):
        self.root = Path(root).resolve()
        manifest = json.loads((self.root / 'manifest.json').read_text())
        self.groups = {}
        for job in manifest['jobs']:
            self.groups.setdefault(job['group'], []).append(job)
        self.completed = {}
        self.published = set()
        self.previous_version = None
        self.winners = []

    def refresh(self, force=False):
        plan_path = self.root / 'execution_plan.json'
        excluded = set(json.loads(plan_path.read_text())['excluded_seq_lens']) if plan_path.exists() else set()
        winners, progress = [], {}
        test_versions = []
        for group, jobs in self.groups.items():
            records = []
            for job in jobs:
                setting = job['setting']
                if setting not in self.completed:
                    summary = self.root / 'trials' / setting / 'training_summary.json'
                    checkpoint = self.root / 'checkpoints' / setting / 'checkpoint.pth'
                    if summary.exists() and checkpoint.exists():
                        record = json.loads(summary.read_text())
                        if record.get('completed') and math.isfinite(record['best_validation_loss']):
                            self.completed[setting] = {key: record[key] for key in
                                ('best_validation_loss', 'best_epoch', 'checkpoint', 'parameters')}
                if setting in self.completed:
                    records.append((self.completed[setting]['best_validation_loss'], setting,
                                    job, self.completed[setting]))
            progress[group] = dict(completed=len(records), total=len(jobs),
                                   cancelled=jobs[0]['config']['seq_len'] in excluded and len(records) < len(jobs))
            if len(records) != len(jobs):
                continue
            _, _, winner, record = min(records, key=lambda item: (item[0], item[1]))
            test_path = self.root / 'trials' / winner['setting'] / 'test_summary.json'
            test = json.loads(test_path.read_text()) if test_path.exists() else None
            test_versions.append((winner['setting'], test_path.stat().st_mtime_ns if test else None))
            winners.append((winner, record, test))
        version = (len(self.completed), tuple(test_versions), tuple(sorted(excluded)))
        self.winners = [winner for winner, _, _ in winners]
        if not force and version == self.previous_version:
            return len(winners)
        rows, across_variants, variants = [], {}, {}
        for winner, record, test in winners:
            group, config = winner['group'], winner['config']
            save_json(self.root / 'best' / (group + '.json'), dict(
                group=group, selected_by='validation MSE only', trials_completed=len(self.groups[group]),
                setting=winner['setting'], model=config['model'], config=config,
                validation_mse=record['best_validation_loss'], best_epoch=record['best_epoch'],
                checkpoint=record['checkpoint']))
            row = dict(dataset=winner['dataset'], seq_len=config['seq_len'], pred_len=config['pred_len'],
                       model=config['model'], learning_rate=config['learning_rate'], d_model=config['d_model'],
                       dropout=config['dropout'], phase_energy=config['phase_energy'],
                       validation_mse=record['best_validation_loss'], checkpoint=record['checkpoint'],
                       test_completed=test is not None, test_mse=test['mse'] if test else None,
                       test_mae=test['mae'] if test else None,
                       inference_ms_per_sample=test['inference_ms_per_sample'] if test else None,
                       parameters=record['parameters'])
            for key in ('gpu_peak_allocated_mib', 'gpu_peak_reserved_mib',
                        'gpu_peak_allocated_pct', 'gpu_device_used_peak_pct'):
                row[key] = test[key] if test else None
            rows.append(row)
            task = (row['dataset'], row['seq_len'], row['pred_len'])
            variants.setdefault(task, []).append(row)
            if group not in self.published:
                print(f'BEST {group}: validation_mse={row["validation_mse"]:.8f} '
                      f'lr={row["learning_rate"]} d={row["d_model"]} dropout={row["dropout"]}', flush=True)
                self.published.add(group)
        expected_variants = {}
        for jobs in self.groups.values():
            job = jobs[0]
            config = job['config']
            task = (job['dataset'], config['seq_len'], config['pred_len'])
            expected_variants.setdefault(task, set()).add(config['model'])
        for task, candidates in variants.items():
            if len(candidates) == len(expected_variants[task]):
                across_variants[f'{task[0]}_L{task[1]}_H{task[2]}'] = min(
                    candidates, key=lambda item: (item['validation_mse'], item['model']))
        save_json(self.root / 'best_results.json', rows)
        if rows:
            stream = io.StringIO(newline='')
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
            atomic_text(self.root / 'best_results.csv', stream.getvalue())
        save_json(self.root / 'best_models_by_validation.json', across_variants)
        save_json(self.root / 'live_best_status.json', dict(
            updated_at_unix=time.time(), completed_training_trials=len(self.completed),
            completed_groups=len(winners), total_groups=len(self.groups),
            tested_winners=sum(test is not None for _, _, test in winners),
            excluded_seq_lens=sorted(excluded),
            cancelled_groups=sum(item['cancelled'] for item in progress.values()),
            groups=progress, selection_metric='validation MSE only',
            test_policy='Live monitor queues each complete group winner immediately; final scheduler skips completed tests'))
        self.previous_version = version
        return len(winners)


class LiveTester:
    """Bounded, persistent test queue sharing the frozen workers' per-trial lock."""
    def __init__(self, root, gpus=('0',), workers=1, min_free_mib=2048, max_attempts=3):
        self.root = Path(root).resolve()
        self.gpus, self.workers = list(gpus), workers
        self.min_free_mib, self.max_attempts = min_free_mib, max_attempts
        self.active = {}
        self.pending = []
        self.waiting_for = None
        self.attempts_path = self.root / 'live_test_attempts.json'
        self.attempts = json.loads(self.attempts_path.read_text()) if self.attempts_path.exists() else {}
        self.source = self.root / 'source/scripts/search_hilbert_multiscale.py'
        self.verified = False

    def verify_source(self):
        if self.verified:
            return
        import hashlib
        manifest = json.loads((self.root / 'manifest.json').read_text())
        for relative, expected in manifest['source_hashes'].items():
            path = self.root / 'source' / relative
            if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
                raise RuntimeError('Frozen source mismatch: ' + relative)
        self.verified = True

    def memory_available(self, gpu):
        if self.min_free_mib == 0:
            return True
        try:
            result = subprocess.run(['nvidia-smi', '-i', gpu, '--query-gpu=memory.free',
                                     '--format=csv,noheader,nounits'], capture_output=True,
                                    text=True, timeout=5, check=True)
            return float(result.stdout.strip().splitlines()[0]) >= self.min_free_mib
        except (OSError, ValueError, subprocess.SubprocessError):
            return False

    def worker_busy(self, trial):
        with (trial / '.worker.lock').open('a') as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                return False
            except BlockingIOError:
                return True

    def tick(self, winners, allow_start=True):
        changed = False
        now = time.time()
        plan_path = self.root / 'execution_plan.json'
        excluded = set(json.loads(plan_path.read_text())['excluded_seq_lens']) if plan_path.exists() else set()
        for setting, item in list(self.active.items()):
            code = item['process'].poll()
            if code is None:
                continue
            trial = self.root / 'trials' / setting
            success = code == 0 and (trial / 'test_summary.json').exists()
            attempt = self.attempts[setting]
            attempt.update(returncode=code, completed=success, finished=now,
                           retry_after=now + 60 * attempt['attempts'] if not success else 0)
            save_json(trial / 'live_test_status.json', attempt)
            print(f'LIVE TEST {"DONE" if success else "FAILED"} {setting} exit={code}', flush=True)
            del self.active[setting]
            changed = True
        self.pending = []
        exhausted = []
        for job in winners:
            setting = job['setting']
            if job['config'].get('seq_len') in excluded:
                continue
            if (self.root / 'trials' / setting / 'test_summary.json').exists() or setting in self.active:
                continue
            attempt = self.attempts.get(setting, {})
            if attempt.get('attempts', 0) >= self.max_attempts:
                exhausted.append(setting)
            else:
                self.pending.append(job)
        self.waiting_for = None
        for job in list(self.pending):
            if not allow_start or len(self.active) >= self.workers:
                break
            setting = job['setting']
            previous = self.attempts.get(setting, {})
            if previous.get('retry_after', 0) > now:
                continue
            trial = self.root / 'trials' / setting
            if self.worker_busy(trial):
                continue
            used = {item['gpu'] for item in self.active.values()}
            candidates = sorted(self.gpus, key=lambda gpu: gpu in used)
            gpu = next((gpu for gpu in candidates if not job['config']['use_gpu'] or
                        self.memory_available(gpu)), None)
            if gpu is None:
                self.waiting_for = f'At least {self.min_free_mib} MiB free GPU memory'
                continue
            self.verify_source()
            spec = trial / 'job.json'
            if not spec.exists():
                save_json(spec, job)
            elif json.loads(spec.read_text()) != job:
                raise RuntimeError('Trial configuration differs from manifest: ' + setting)
            env = os.environ.copy()
            env.update(CUDA_VISIBLE_DEVICES=gpu if job['config']['use_gpu'] else '',
                       OMP_NUM_THREADS='2', MKL_NUM_THREADS='2', PYTHONUNBUFFERED='1')
            command = [sys.executable, '-u', str(self.source), '--worker', str(spec), '--phase', 'test']
            log = trial / 'test.log'
            with log.open('a') as stream:
                stream.write(f'\n=== LIVE TEST {time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())} ===\n')
                stream.flush()
                process = subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT,
                                           stdin=subprocess.DEVNULL, cwd=self.root / 'source', env=env)
            self.active[setting] = dict(process=process, gpu=gpu, started=now)
            self.attempts[setting] = dict(attempts=previous.get('attempts', 0) + 1,
                                          started=now, pid=process.pid, gpu=gpu,
                                          completed=False, retry_after=0, log=str(log))
            self.pending.remove(job)
            print(f'LIVE TEST START GPU={gpu} {setting}', flush=True)
            changed = True
        if changed:
            save_json(self.attempts_path, self.attempts)
        save_json(self.root / 'live_test_queue.json', dict(
            updated_at_unix=now, active=[dict(setting=setting, pid=item['process'].pid,
                gpu=item['gpu'], started=item['started']) for setting, item in self.active.items()],
            pending=[job['setting'] for job in self.pending], failed=exhausted,
            completed=sum((self.root / 'trials' / job['setting'] / 'test_summary.json').exists()
                          for job in winners), max_workers=self.workers, waiting_for=self.waiting_for))
        return changed

    def close(self):
        # Only stop test children owned by this monitor. Training belongs to
        # the separate scheduler and is never touched here.
        for item in self.active.values():
            if item['process'].poll() is None:
                item['process'].terminate()
        for item in self.active.values():
            item['process'].wait()


def scheduler_running(root):
    path = root / '.scheduler.lock'
    if not path.exists():
        return False
    with path.open('a') as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return False
        except BlockingIOError:
            return True


def launch_root(command):
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--run-dir', default='logs/HilbertSVDMultiscale_main')
    return Path(parser.parse_known_args(command)[0].run_dir).resolve()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', default='logs/HilbertSVDMultiscale_main')
    parser.add_argument('--interval', type=float, default=15.)
    parser.add_argument('--once', action='store_true')
    parser.add_argument('--attach', action='store_true')
    parser.add_argument('--report-only', action='store_true', help='Publish best without launching tests')
    parser.add_argument('--test-gpus', default=os.environ.get('LIVE_TEST_GPUS'))
    parser.add_argument('--test-workers', type=int, default=int(os.environ.get('LIVE_TEST_WORKERS', '1')))
    parser.add_argument('--test-min-free-mib', type=int, default=2048)
    parser.add_argument('--test-max-attempts', type=int, default=3)
    parser.add_argument('--launch', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.interval <= 0:
        parser.error('--interval must be positive')
    if min(args.test_workers, args.test_max_attempts) < 1 or args.test_min_free_mib < 0:
        parser.error('Invalid live test concurrency/retry/memory settings')
    gpu_parser = argparse.ArgumentParser(add_help=False)
    gpu_parser.add_argument('--gpus', default='0')
    inferred_gpus = gpu_parser.parse_known_args(args.launch or [])[0].gpus
    test_gpus = [gpu.strip() for gpu in (args.test_gpus or inferred_gpus).split(',')]
    if not all(test_gpus) or len(set(test_gpus)) != len(test_gpus):
        parser.error('--test-gpus must contain distinct, nonempty GPU identifiers')
    process = None
    if args.launch:
        # Keep help/dry-run side-effect free and preserve the original CLI.
        if any(option in args.launch for option in ('--dry-run', '--help', '-h')):
            raise SystemExit(subprocess.call(args.launch))
        root = launch_root(args.launch)
        process = subprocess.Popen(args.launch)
    else:
        root = Path(args.run_dir).resolve()
        if not (args.attach or args.once):
            parser.error('Choose --once, --attach or --launch COMMAND ...')
    stopped = False

    def stop(signum, frame):
        nonlocal stopped
        stopped = True
        if process is not None and process.poll() is None:
            process.send_signal(signum)

    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, stop)
    reporter = lock = tester = None
    next_refresh = 0.
    try:
        while True:
            running = process.poll() is None if process else scheduler_running(root)
            if (root / 'manifest.json').exists() and lock is None:
                candidate = (root / '.live_best.lock').open('a')
                try:
                    fcntl.flock(candidate, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    candidate.close()
                    if args.once:
                        raise SystemExit('A live best reporter is already running')
                else:
                    lock = candidate
                    reporter = Reporter(root)
                    if not args.report_only and not args.once:
                        tester = LiveTester(root, test_gpus, args.test_workers,
                                            args.test_min_free_mib, args.test_max_attempts)
            if reporter and (time.monotonic() >= next_refresh or not running or args.once):
                reporter.refresh(force=not running)
                next_refresh = time.monotonic() + args.interval
            if tester:
                try:
                    if tester.tick(reporter.winners, allow_start=not stopped):
                        reporter.refresh(force=True)
                except Exception as error:
                    # A live-test infrastructure error must not terminate the
                    # independent training scheduler launched by this wrapper.
                    save_json(root / 'live_test_error.json', dict(error=repr(error), time=time.time()))
                    print('LIVE TEST QUEUE DISABLED:', repr(error), flush=True)
                    tester.close()
                    tester = None
            has_tests = tester is not None and (tester.active or tester.pending)
            if args.once or (not running and not has_tests) or (stopped and process is None):
                break
            time.sleep(min(1., args.interval))
    finally:
        if tester:
            tester.close()
        if lock:
            lock.close()
        if process is not None and process.poll() is None:
            process.terminate()
            process.wait()
    if process is not None:
        raise SystemExit(process.returncode)
    if reporter is None and args.once:
        raise SystemExit('No manifest found')


if __name__ == '__main__':
    main()
