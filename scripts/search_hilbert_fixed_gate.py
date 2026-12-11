"""Batched validation-only search for the learned-temperature Hilbert model.

Uses isolated processes and a frozen source snapshot. No existing experiment
files or processes are changed. Test only validation winners after all trials.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
from datetime import datetime
import fcntl
import hashlib
from itertools import zip_longest
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from types import SimpleNamespace
from uuid import uuid4
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.run_hilbert import DATASETS, build_commands
from scripts.run_hilbert_fixed_gate import MODEL, NAMES, progress
from scripts.search_hilbert_direct import BASE, candidates, canonical, inspect_data, invalid_reason, save_json

NAMESPACE = MODEL + '_search'
DEFAULT_DATASETS = [name for name in NAMES if name != 'Traffic']
SPACE = ROOT / 'scripts/long_term_forecast/HilbertSVDDirectFixedGate_search.json'


def plan_jobs(args, configs, data):
    # Interleave datasets so adjacent workers do not all train the same dataset.
    return [dict(id=f't{trial:02d}_{name}_L{length}_H{horizon}', trial=trial,
                 dataset=name, seq_len=length, pred_len=horizon, parameters=params,
                 skip_reason=invalid_reason(data[name]['split'], length, horizon))
            for trial, params in enumerate(configs) for length in args.seq_lens
            for horizon in args.pred_lens
            for name in (args.datasets[trial % len(args.datasets):]
                         + args.datasets[:trial % len(args.datasets)])]


def job_dirs(log_root, plot_root, job):
    relative = Path(f"trial_{job['trial']:02d}") / job['dataset'] / f"L{job['seq_len']}_H{job['pred_len']}"
    return log_root / relative, plot_root / relative


def load_task_results(log_root, jobs):
    """Task statuses are authoritative; summary may be partial after a restart."""
    rows = {}
    for job in jobs:
        directory, _ = job_dirs(log_root, log_root, job)
        path = directory / 'status.json'
        if path.is_file():
            result = json.loads(path.read_text())
            if result['id'] != job['id']:
                raise ValueError('Task status ID does not match its path: ' + str(path))
            rows[result['id']] = result
    return rows


def write_summary(log_root, rows, stem='summary'):
    ordered = sorted(rows.values(), key=lambda r: (r['trial'], r['dataset'], r['seq_len'], r['pred_len']))
    fields = ['id', 'trial', 'dataset', 'seq_len', 'pred_len', 'status', 'validation_mse',
              'best_epoch', 'epochs_completed', 'parameters', 'seconds', 'skip_reason',
              'error', 'checkpoint', 'log_dir']
    save_json(log_root / (stem + '.json'), ordered)
    temp = log_root / (stem + '.csv.tmp')
    with temp.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows({**r, 'parameters': json.dumps(r['parameters'], sort_keys=True)} for r in ordered)
    temp.replace(log_root / (stem + '.csv'))


def command_for(args, job, attempt, plot_dir, source, checkpoints, test=False):
    dataset = canonical(job['dataset'])
    folder, filename, *_ = DATASETS[dataset]
    env = dict(MODEL=MODEL, SEQ_LEN=str(job['seq_len']), LABEL_LEN='48',
               ROOT_PATH=str(ROOT / 'dataset' / folder), DATA_PATH=filename,
               TRAIN_EPOCHS=str(args.epochs), PATIENCE=str(args.patience),
               GPU=str(args.gpu), USE_GPU=str(not args.cpu).lower(),
               RANDOM_SEED=str(args.seed), TORCH_THREADS=str(args.threads), NUM_WORKERS='0',
               CHECKPOINTS=str(checkpoints), LOG_DIR=str(attempt / 'train'), DES=job['id'])
    env.update({k.upper(): str(v) for k, v in job['parameters'].items()})
    command = build_commands(dataset, [job['pred_len']], test=test, env=env)[0]
    command[2] = str(source / 'run.py')
    command += ['--results_dir', str(attempt / 'metrics'), '--test_results_dir', str(plot_dir),
                '--metrics_only', '--stream_test_plot_count', str(args.plot_count if test else 0)]
    if not test:
        command.append('--skip_test')
    return command


def select_winners(rows, trial_count):
    groups = {}
    for row in rows:
        groups.setdefault((row['dataset'], row['seq_len'], row['pred_len']), []).append(row)
    winners, incomplete = [], []
    for key, group in sorted(groups.items()):
        if all(r['status'] == 'skipped' for r in group):
            continue
        done = [r for r in group if r['status'] == 'complete']
        if len({r['trial'] for r in done}) == trial_count:
            winners.append(min(done, key=lambda r: (r['validation_mse'], r['trial'])))
        else:
            incomplete.append(dict(dataset=key[0], seq_len=key[1], pred_len=key[2],
                                   completed=len(done), expected=trial_count))
    return winners, incomplete


def run_batches(jobs, trial_batch_size, parallel, execute, record, stopped):
    batches = {}
    for job in jobs:
        batches.setdefault(job['trial'] // trial_batch_size, []).append(job)
    for index, group in sorted(batches.items()):
        if stopped.is_set():
            break
        # Round-robin configurations within the batch. Dataset order is rotated
        # per trial, so initial workers also tend to use different datasets.
        per_trial = {}
        for job in group:
            per_trial.setdefault(job['trial'], []).append(job)
        group = [job for row in zip_longest(*per_trial.values()) for job in row if job is not None]
        progress('BATCH', index + 1, 'trials', sorted({j['trial'] for j in group}), 'jobs', len(group))
        with ThreadPoolExecutor(max_workers=parallel) as pool:
            futures = [pool.submit(execute, job) for job in group]
            for future in as_completed(futures):
                record(future.result())


def process_identity(pid):
    try:
        stat = Path(f'/proc/{pid}/stat').read_text().split(') ', 1)[1].split()
        return None if stat[0] == 'Z' else stat[19]
    except (FileNotFoundError, ProcessLookupError):
        return None


def wait_for_processes(pids, stopped):
    identities = {pid: process_identity(pid) for pid in pids}
    identities = {pid: token for pid, token in identities.items() if token is not None}
    while identities and not stopped.is_set():
        identities = {pid: token for pid, token in identities.items() if process_identity(pid) == token}
        if identities:
            progress('WAIT for existing experiments:', sorted(identities), '(no training launched)')
            stopped.wait(30)


class Runner:
    def __init__(self, args, log_root, plot_root):
        self.args, self.log_root, self.plot_root = args, log_root, plot_root
        self.source = log_root / 'source'
        self.stopped = threading.Event()
        self.lock = threading.Lock()
        self.processes = set()

    def stop(self, signum, frame):
        self.stopped.set()
        with self.lock:
            for process in self.processes:
                if process.poll() is None:
                    process.terminate()

    def run(self, job, test=False):
        import numpy as np
        directory, plots = job_dirs(self.log_root, self.plot_root, job)
        directory.mkdir(parents=True, exist_ok=True)
        status_path = directory / ('test_status.json' if test else 'status.json')
        if status_path.exists():
            previous = json.loads(status_path.read_text())
            if previous['status'] == 'skipped':
                return previous
            if previous['status'] == 'complete' and Path(previous['checkpoint']).is_file():
                if not test or Path(previous['metrics_path']).is_file():
                    progress('RESUME', job['id'], 'test' if test else 'train')
                    return previous
        result = {**job, 'status': 'running'}
        if self.stopped.is_set():
            return dict(result, status='cancelled')
        if job['skip_reason']:
            result['status'] = 'skipped'
            save_json(status_path, result)
            return result
        # Retries use new attempt directories, retaining failed logs/checkpoints.
        attempt_name = ('test_' if test else 'train_') + uuid4().hex[:12]
        attempt = directory / attempt_name
        attempt.mkdir(exist_ok=False)
        test_plots = plots / attempt_name
        checkpoints = Path(job['checkpoint']).parent.parent if test else attempt / 'checkpoints'
        command = command_for(self.args, job, attempt, test_plots, self.source, checkpoints, test)
        save_json(attempt / 'command.json', command)
        result.update(log_dir=str(attempt), test_results_dir=str(test_plots))
        save_json(status_path, result)
        started = time.monotonic()
        progress('START', 'test' if test else 'train', job['id'])
        try:
            child_env = dict(os.environ, MPLBACKEND='Agg', PYTHONUNBUFFERED='1',
                             OMP_NUM_THREADS=str(self.args.threads), MKL_NUM_THREADS=str(self.args.threads))
            with (attempt / 'launch.log').open('x') as handle:
                with self.lock:
                    if self.stopped.is_set():
                        raise InterruptedError('Search cancelled')
                    process = subprocess.Popen(command, cwd=self.source, env=child_env,
                                               stdout=handle, stderr=subprocess.STDOUT)
                    self.processes.add(process)
                try:
                    code = process.wait()
                finally:
                    with self.lock:
                        self.processes.discard(process)
            if code:
                raise RuntimeError(f'run.py exited {code}; see {attempt}')
            if not test:
                summaries = list(checkpoints.glob('*/training_summary.json'))
                if len(summaries) != 1:
                    raise RuntimeError(f'Expected one training summary; found {len(summaries)}')
                summary = json.loads(summaries[0].read_text())
                save_json(attempt / 'training_summary.json', summary)
                if not math.isfinite(summary['best_validation_loss']):
                    raise ValueError('Nonfinite validation MSE')
                result.update(validation_mse=summary['best_validation_loss'],
                              best_epoch=summary['best_epoch'], epochs_completed=summary['epochs_completed'],
                              checkpoint=summary['checkpoint'], setting=summary['setting'])
            else:
                metrics_path = attempt / 'metrics' / job['setting'] / 'metrics.npy'
                values = np.load(metrics_path).tolist()
                if not np.isfinite(values[:3]).all():
                    raise ValueError('Nonfinite test metrics')
                result.update(metrics_path=str(metrics_path))
                result.update(dict(zip(['test_mae', 'test_mse', 'test_rmse', 'test_mape', 'test_mspe'],
                                       [v if math.isfinite(v) else None for v in values])))
                save_json(attempt / 'metrics.json', {k: v for k, v in result.items() if k.startswith('test_')})
            result['status'] = 'complete'
        except Exception as error:
            result.update(status='cancelled' if self.stopped.is_set() else 'failed', error=str(error))
        result['seconds'] = round(time.monotonic() - started, 3)
        save_json(status_path, result)
        return result


def snapshot_source(destination):
    destination.mkdir(exist_ok=False)
    for name in ('models', 'layers', 'exp', 'data_provider', 'utils'):
        shutil.copytree(ROOT / name, destination / name, ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    shutil.copy2(ROOT / 'run.py', destination / 'run.py')
    for path in ('scripts/search_hilbert_fixed_gate.py', 'scripts/run_hilbert.py',
                 'scripts/run_hilbert_fixed_gate.py', 'scripts/search_hilbert_direct.py',
                 'scripts/long_term_forecast/HilbertSVDDirectFixedGate_search.sh'):
        target = destination / path
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / path, target)
    return {str(p.relative_to(destination)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in destination.rglob('*') if p.is_file()}


def verify_source(source, hashes):
    for path, expected in hashes.items():
        if hashlib.sha256((source / path).read_bytes()).hexdigest() != expected:
            raise ValueError(f'Source snapshot changed: {path}')


def validate_reuse(source_root, plan):
    """Only reuse results with identical training semantics and dataset files."""
    previous = json.loads((source_root / 'plan.json').read_text())
    if previous['model'] != plan['model']:
        raise ValueError('Cannot reuse a different model')
    for key in ('epochs', 'patience', 'seed', 'threads', 'cpu'):
        if previous['options'][key] != plan['options'][key]:
            raise ValueError('Reuse training option differs: ' + key)
    def scientific_hashes(value):
        return {p: h for p, h in value['source_hashes'].items()
                if not p.startswith('scripts/') or p == 'scripts/run_hilbert.py'}
    if scientific_hashes(previous) != scientific_hashes(plan):
        raise ValueError('Reuse model/training/data-loader source differs')
    verify_source(source_root / 'source', previous['source_hashes'])
    for name in set(previous['data']) & set(plan['data']):
        for key in ('path', 'size', 'mtime_ns', 'split', 'channels'):
            if previous['data'][name][key] != plan['data'][name][key]:
                raise ValueError(f'Reuse dataset differs: {name}/{key}')
    return previous


def reuse_completed(source_root, log_root, plot_root, jobs, plan):
    """Import metadata only; old checkpoints are read, never overwritten."""
    previous = validate_reuse(source_root, plan)
    old_jobs = {j['id']: j for j in previous['jobs']}
    imported = []
    for job in jobs:
        old = old_jobs.get(job['id'])
        if old is None or any(old[k] != job[k] for k in
                              ('dataset', 'seq_len', 'pred_len', 'parameters')):
            continue
        old_dir, _ = job_dirs(source_root, source_root, old)
        status_path = old_dir / 'status.json'
        if not status_path.is_file():
            continue
        status = json.loads(status_path.read_text())
        if status['status'] != 'complete' or not Path(status['checkpoint']).is_file():
            continue
        if not math.isfinite(status['validation_mse']):
            continue
        directory, _ = job_dirs(log_root, plot_root, job)
        target = directory / 'status.json'
        if target.exists():
            continue
        result = {**status, 'reused_from': str(source_root), 'reused_status': str(status_path)}
        save_json(target, result)
        imported.append(job['id'])
    save_json(log_root / ('reuse_' + uuid4().hex[:8] + '.json'),
              dict(source=str(source_root), imported=imported, count=len(imported)))
    progress('REUSED completed checkpoints:', len(imported), 'from', source_root)
    return imported


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--datasets', nargs='+', choices=NAMES, default=DEFAULT_DATASETS)
    parser.add_argument('--seq-lens', nargs='+', type=int, choices=[96, 192, 336, 720], default=[96, 720])
    parser.add_argument('--pred-lens', nargs='+', type=int, default=[96, 192, 336, 720])
    parser.add_argument('--trials', type=int, default=32)
    parser.add_argument('--trial-batch-size', type=int, default=4)
    parser.add_argument('--parallel', type=int, default=5)
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--patience', type=int, default=10)
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--seed', type=int, default=2021)
    parser.add_argument('--plot-count', type=int, default=8)
    parser.add_argument('--space', type=Path, default=SPACE)
    parser.add_argument('--run-id')
    parser.add_argument('--resume', help='Resume an existing search run ID; original search settings are restored')
    parser.add_argument('--reuse-from', help='Read compatible completed checkpoints from a previous search run ID')
    parser.add_argument('--wait-pids', type=int, nargs='+', default=[])
    parser.add_argument('--cpu', action='store_true', help='For small CPU smoke tests')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args(argv)
    if args.reuse_from and not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', args.reuse_from):
        parser.error('Invalid reuse source run ID')
    if args.resume and args.run_id:
        parser.error('Use either --resume or --run-id')
    if args.resume and args.reuse_from:
        parser.error('Resume restores the original reuse source; do not pass --reuse-from again')
    run_id = args.resume or args.run_id or (datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%Y%m%d_%H%M%S')
                                           + '_' + uuid4().hex[:8])
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', run_id):
        parser.error('Invalid run ID')
    log_root, plot_root = ROOT / 'logs' / NAMESPACE / run_id, ROOT / 'test_results' / NAMESPACE / run_id
    if args.resume:
        plan = json.loads((log_root / 'plan.json').read_text())
        runtime = {k: getattr(args, k) for k in ('parallel', 'trial_batch_size', 'gpu', 'wait_pids', 'dry_run', 'resume')}
        args = SimpleNamespace(**{**plan['options'], **runtime})
        data, jobs = plan['data'], plan['jobs']
        verify_source(log_root / 'source', plan['source_hashes'])
        # Avoid mixing results if underlying datasets were replaced.
        for entry in data.values():
            stat = Path(entry['path']).stat()
            if stat.st_size != entry['size'] or stat.st_mtime_ns != entry['mtime_ns']:
                raise ValueError('Dataset changed since this search: ' + entry['path'])
    else:
        if log_root.exists() or plot_root.exists():
            parser.error('Run directory exists; use a new name or --resume')
    if min(args.parallel, args.trial_batch_size, args.trials, args.epochs, args.patience, args.threads) < 1:
        parser.error('Counts and concurrency must be positive')
    if args.plot_count < 0 or min(args.pred_lens) < 1 or any(pid <= 0 for pid in args.wait_pids):
        parser.error('Invalid plot count, prediction length or PID')
    for values in (args.datasets, args.seq_lens, args.pred_lens):
        if len(set(values)) != len(values):
            parser.error('Duplicate datasets/lengths')
    if not args.resume:
        space = json.loads(Path(args.space).read_text())
        configs = candidates(space, args.trials, args.seed)
        data = inspect_data(args.datasets)
        jobs = plan_jobs(args, configs, data)
        log_root.mkdir(parents=True, exist_ok=False)
        plot_root.mkdir(parents=True, exist_ok=False)
        hashes = snapshot_source(log_root / 'source')
        options = {**vars(args), 'space': str(args.space)}
        plan = dict(model=MODEL, options=options, candidates=configs, space=space,
                    data=data, jobs=jobs, source_hashes=hashes)
        save_json(log_root / 'plan.json', plan)
    progress('RUN_ID:', run_id, '\nLOGS:', log_root, '\nPLOTS:', plot_root)
    progress('CONFIGS:', args.trials, 'JOBS:', len(jobs), 'RUNNABLE:', sum(not j['skip_reason'] for j in jobs),
             'PARALLEL:', args.parallel, 'CONFIGS PER BATCH:', args.trial_batch_size)
    reuse_root = None
    if getattr(args, 'reuse_from', None):
        reuse_root = ROOT / 'logs' / NAMESPACE / args.reuse_from
        if reuse_root == log_root:
            parser.error('Reuse source must be a different run')
        validate_reuse(reuse_root, plan)
        progress('REUSE SOURCE:', reuse_root, '(completed results will be read after waiting)')
    if args.dry_run:
        progress('Dry run: plan and source saved; no training started.')
        return 0
    # A second --resume cannot race an active writer.
    with (log_root / 'run.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        runner = Runner(args, log_root, plot_root)
        signal.signal(signal.SIGTERM, runner.stop)
        signal.signal(signal.SIGINT, runner.stop)
        wait_for_processes(args.wait_pids, runner.stopped)
        if runner.stopped.is_set():
            return 130
        if reuse_root is not None:
            reuse_completed(reuse_root, log_root, plot_root, jobs, plan)
        if not args.cpu:
            import torch
            if not torch.cuda.is_available() or not 0 <= args.gpu < torch.cuda.device_count():
                raise RuntimeError('Selected CUDA GPU unavailable; refusing CPU fallback')
        # Preload ALL persisted tasks before the executor starts. Otherwise a
        # resume overwrites the historical summary with only revisited jobs.
        rows = load_task_results(log_root, jobs)
        write_summary(log_root, rows)

        def record(result):
            rows[result['id']] = result
            write_summary(log_root, rows)
            progress(result['status'].upper(), result['id'], 'val=', result.get('validation_mse', '-'), result.get('error', ''))

        run_batches(jobs, args.trial_batch_size, args.parallel, runner.run, record, runner.stopped)
        if runner.stopped.is_set():
            return 130
        winners, incomplete = select_winners(list(rows.values()), args.trials)
        save_json(log_root / 'best_by_dataset_length_horizon.json', winners)
        save_json(log_root / 'incomplete_groups.json', incomplete)
        tested = []
        with ThreadPoolExecutor(max_workers=args.parallel) as pool:
            futures = [pool.submit(runner.run, winner, True) for winner in winners]
            for future in as_completed(futures):
                result = future.result()
                tested.append(result)
                save_json(log_root / 'best_test_results.json', tested)
                progress('TEST', result['status'], result['id'], 'mse=', result.get('test_mse', '-'))
        failed = sum(r['status'] != 'complete' for r in tested)
        progress('FINISHED: winners=', len(winners), 'incomplete groups=', len(incomplete), 'test failures=', failed)
        return 1 if incomplete or failed else 0


if __name__ == '__main__':
    raise SystemExit(main())
