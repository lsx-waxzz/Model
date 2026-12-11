"""Run one parameter set for learnable energy/rank, with dynamically scheduled parallel jobs and isolated outputs."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
from datetime import datetime
import hashlib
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
from uuid import uuid4
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.run_hilbert import build_commands, DATASET_HORIZONS
from scripts.search_hilbert_direct import canonical, inspect_data, invalid_reason, save_json

MODEL = 'HilbertSVDDirectLearnable'
BASE = dict(phase_energy=0.7, d_model=64, learning_rate=0.001,
            dropout=0.1, weight_decay=0.0)
NAMES = ['ETTh1', 'ETTh2', 'ETTm1', 'ETTm2', 'Weather', 'ECL', 'NN5',
         'Solar', 'Exchange', 'US_Birth', 'ZafNoo', 'ILI']
PRINT_LOCK = threading.Lock()


def progress(*parts):
    with PRINT_LOCK:
        print(*parts, flush=True)


def plan_jobs(args, data):
    return [dict(id=f'{name}_L{length}_H{horizon}', dataset=name,
                 seq_len=length, pred_len=horizon,
                 skip_reason=invalid_reason(data[name]['split'], length, horizon))
            for name in args.datasets for length in args.seq_lens
            for horizon in (args.pred_lens or DATASET_HORIZONS.get(canonical(name), [96, 192, 336, 720]))]


def parameters_for(args):
    return {**BASE, 'phase_energy': getattr(args, 'phase_energy', BASE['phase_energy'])}


def command_for(args, job, log_dir, plot_dir):
    # Explicit environment dictionary prevents ambient search/model overrides.
    env = dict(MODEL=MODEL, SEQ_LEN=str(job['seq_len']), LABEL_LEN='48',
               TRAIN_EPOCHS=str(args.epochs), PATIENCE=str(args.patience),
               GPU=str(args.gpu), USE_GPU=str(not args.cpu).lower(),
               RANDOM_SEED=str(args.seed), TORCH_THREADS=str(args.threads),
               NUM_WORKERS='0', CHECKPOINTS=str(log_dir / 'checkpoints'),
               LOG_DIR=str(log_dir / 'train'), DES=job['id'])
    env.update({k.upper(): str(v) for k, v in parameters_for(args).items()})
    command = build_commands(canonical(job['dataset']), [job['pred_len']], env=env)[0]
    return command + ['--results_dir', str(log_dir / 'metrics'),
                      '--test_results_dir', str(plot_dir), '--metrics_only',
                      '--stream_test_plot_count', str(args.plot_count)]


def run_jobs(jobs, workers, execute, record):
    """Keep up to `workers` independent combinations active until the queue drains.

    Round-robin datasets avoids scheduling every heavy ECL/Solar job together.
    Unlike one worker per dataset, idle slots can run remaining horizons from
    the same dataset near the end of the sweep.
    """
    groups = {}
    for job in jobs:
        groups.setdefault(job['dataset'], []).append(job)
    ordered = [group[index] for index in range(max(map(len, groups.values()), default=0))
               for group in groups.values() if index < len(group)]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(execute, job) for job in ordered]
        for future in as_completed(futures):
            record(future.result())


class Runner:
    def __init__(self, args, log_root, plot_root):
        self.args, self.log_root, self.plot_root = args, log_root, plot_root
        self.stopped = threading.Event()
        self.lock = threading.Lock()
        self.processes = set()

    def stop(self, signum, frame):
        self.stopped.set()
        with self.lock:
            for process in self.processes:
                if process.poll() is None:
                    process.terminate()

    def run(self, job):
        import numpy as np
        relative = Path(job['dataset']) / f"L{job['seq_len']}_H{job['pred_len']}"
        log_dir, plot_dir = self.log_root / relative, self.plot_root / relative
        log_dir.mkdir(parents=True, exist_ok=False)
        result = {**job, 'status': 'running', 'log_dir': str(log_dir),
                  'test_results_dir': str(plot_dir)}
        command = command_for(self.args, job, log_dir, plot_dir)
        save_json(log_dir / 'command.json', command)
        save_json(log_dir / 'config.json', dict(job=job, parameters=parameters_for(self.args),
                  selection='learnable energy threshold and continuous rank; soft masks', options=vars(self.args)))
        started = time.monotonic()
        if job['skip_reason']:
            result['status'] = 'skipped'
        elif self.stopped.is_set():
            result['status'] = 'cancelled'
        else:
            plot_dir.mkdir(parents=True, exist_ok=False)
            save_json(log_dir / 'status.json', result)
            progress('START', job['id'], 'log:', log_dir)
            try:
                child_env = dict(os.environ, MPLBACKEND='Agg', PYTHONUNBUFFERED='1',
                                 OMP_NUM_THREADS=str(self.args.threads),
                                 MKL_NUM_THREADS=str(self.args.threads))
                with (log_dir / 'launch.log').open('x') as handle:
                    with self.lock:
                        if self.stopped.is_set():
                            raise InterruptedError('Run cancelled')
                        process = subprocess.Popen(command, cwd=ROOT, env=child_env,
                                                   stdout=handle, stderr=subprocess.STDOUT)
                        self.processes.add(process)
                    try:
                        returncode = process.wait()
                    finally:
                        with self.lock:
                            self.processes.discard(process)
                if returncode:
                    raise RuntimeError(f'run.py exited with code {returncode}; see {log_dir}')
                summaries = list((log_dir / 'checkpoints').glob('*/training_summary.json'))
                if len(summaries) != 1:
                    raise RuntimeError(f'Expected one training summary, found {len(summaries)}')
                summary = json.loads(summaries[0].read_text())
                save_json(log_dir / 'training_summary.json', summary)
                selection = summary['best_spectral_selection']
                save_json(log_dir / 'learned_selection.json', selection)
                result.update(learned_energy=selection['energy_threshold'],
                              learned_r=selection['rank_parameter'],
                              effective_rank=selection['effective_rank'])
                metrics_path = log_dir / 'metrics' / summary['setting'] / 'metrics.npy'
                metrics = np.load(metrics_path).tolist()
                if not np.isfinite(metrics[:3]).all() or not math.isfinite(summary['best_validation_loss']):
                    raise ValueError('Nonfinite validation/test metrics')
                result.update(status='complete', validation_mse=summary['best_validation_loss'],
                              best_epoch=summary['best_epoch'], epochs_completed=summary['epochs_completed'],
                              checkpoint=summary['checkpoint'], metrics_path=str(metrics_path))
                result.update(dict(zip(['test_mae', 'test_mse', 'test_rmse', 'test_mape', 'test_mspe'],
                                       [v if math.isfinite(v) else None for v in metrics])))
                save_json(log_dir / 'metrics.json', {k: v for k, v in result.items() if k.startswith('test_')})
            except Exception as error:
                result.update(status='cancelled' if self.stopped.is_set() else 'failed', error=str(error))
        result['seconds'] = round(time.monotonic() - started, 3)
        save_json(log_dir / 'status.json', result)
        return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--datasets', nargs='+', choices=NAMES, default=NAMES)
    parser.add_argument('--seq-lens', nargs='+', type=int, default=[96, 720])
    parser.add_argument('--pred-lens', nargs='+', type=int, help='Override dataset horizons; default ILI/NN5=24,36,48,60; others=96,192,336,720')
    parser.add_argument('--phase-energy', type=float, default=0.7, help='Initial learnable energy threshold in (0, 1)')
    parser.add_argument('--parallel', type=int, default=6, help='Concurrent training jobs on the selected GPU; dynamically filled slots')
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--patience', type=int, default=20)
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--seed', type=int, default=2021)
    parser.add_argument('--plot-count', type=int, default=8)
    parser.add_argument('--run-id', help='New directory name; an existing name is rejected')
    parser.add_argument('--dry-run', action='store_true', help='Write plan and commands, without training')
    parser.add_argument('--cpu', action='store_true', help='CPU smoke testing only')
    args = parser.parse_args(argv)
    if not 0 < args.phase_energy < 1:
        parser.error('phase-energy must be in (0, 1)')
    if min(args.parallel, args.epochs, args.patience, args.threads) < 1 or args.plot_count < 0:
        parser.error('parallel/epochs/patience/threads must be positive; plot-count must be nonnegative')
    if min(args.seq_lens) < 3 or (args.pred_lens and min(args.pred_lens) < 1):
        parser.error('seq-lens must be >= 3 and pred-lens >= 1')
    for values in (args.datasets, args.seq_lens, args.pred_lens):
        if values is not None and len(set(values)) != len(values):
            parser.error('Duplicate datasets or lengths are not allowed')
    run_id = args.run_id or (f'energy{args.phase_energy:g}_' + datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%Y%m%d_%H%M%S')
                             + '_' + uuid4().hex[:8])
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', run_id):
        parser.error('run-id must be a simple directory name')
    log_root = ROOT / 'logs' / MODEL / run_id
    plot_root = ROOT / 'test_results' / MODEL / run_id
    if log_root.exists() or plot_root.exists():
        parser.error('Run directory already exists; choose a new run-id to avoid overwriting')
    # Fail before launching any expensive work if a dataset is malformed.
    data = inspect_data(args.datasets)
    jobs = plan_jobs(args, data)
    log_root.mkdir(parents=True, exist_ok=False)
    plot_root.mkdir(parents=True, exist_ok=False)
    source_paths = ['models/HilbertSVDDirectLearnable.py', 'scripts/run_hilbert_learnable.py',
                    'scripts/long_term_forecast/HilbertSVDDirectLearnable.sh',
                    'scripts/long_term_forecast/HilbertSVDDirectLearnable_energy_sweep.sh',
                    'scripts/run_hilbert.py', 'scripts/search_hilbert_direct.py', 'run.py',
                    'exp/exp_basic.py', 'exp/exp_long_term_forecasting.py',
                    'data_provider/data_factory.py', 'data_provider/data_loader.py',
                    'utils/experiment_setting.py', 'utils/tools.py', 'utils/hilbert_runtime.py',
                    'models/HilbertSVDDirectLearnable.md']
    for path in source_paths:
        destination = log_root / 'source' / path
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / path, destination)
    save_json(log_root / 'plan.json', dict(model=MODEL, run_id=run_id, options=vars(args),
              parameters=parameters_for(args), data=data, jobs=jobs,
              source_hashes={p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest() for p in source_paths}))
    save_json(log_root / 'commands.json', [command_for(args, job,
              log_root / job['dataset'] / f"L{job['seq_len']}_H{job['pred_len']}",
              plot_root / job['dataset'] / f"L{job['seq_len']}_H{job['pred_len']}") for job in jobs])
    print('RUN_ID:', run_id, '\nLOGS:', log_root, '\nPLOTS:', plot_root, flush=True)
    print(f'Planned {len(jobs)} combinations; runnable={sum(not j["skip_reason"] for j in jobs)}; '
          f'parallel jobs={args.parallel}; energy_init={args.phase_energy}; energy/rank=learnable', flush=True)
    for job in jobs:
        if job['skip_reason']:
            print('SKIP', job['id'], job['skip_reason'], flush=True)
    (log_root / 'runner.pid').write_text(str(os.getpid()) + '\n')
    if args.dry_run:
        print('Dry run complete; no training launched.', flush=True)
        return 0
    runner = Runner(args, log_root, plot_root)
    signal.signal(signal.SIGTERM, runner.stop)
    signal.signal(signal.SIGINT, runner.stop)
    rows, record_lock = [], threading.Lock()
    fields = ['id', 'dataset', 'seq_len', 'pred_len', 'status', 'validation_mse',
              'best_epoch', 'epochs_completed', 'test_mse', 'test_mae', 'test_rmse',
              'test_mape', 'test_mspe', 'seconds', 'skip_reason', 'error',
              'checkpoint', 'metrics_path', 'log_dir', 'test_results_dir',
              'learned_energy', 'learned_r', 'effective_rank']

    def record(result):
        with record_lock:
            rows.append(result)
            ordered = sorted(rows, key=lambda r: (args.datasets.index(r['dataset']), r['seq_len'], r['pred_len']))
            save_json(log_root / 'summary.json', ordered)
            temp = log_root / 'summary.csv.tmp'
            with temp.open('w', newline='') as handle:
                writer = csv.DictWriter(handle, fieldnames=fields)
                writer.writeheader()
                writer.writerows(ordered)
            temp.replace(log_root / 'summary.csv')
            progress(result['status'].upper(), result['id'],
                     f"test_mse={result.get('test_mse', '-')}", result.get('error', ''))

    run_jobs(jobs, args.parallel, runner.run, record)
    counts = {status: sum(r['status'] == status for r in rows)
              for status in ('complete', 'skipped', 'failed', 'cancelled')}
    print('FINISHED', json.dumps(counts), 'summary:', log_root / 'summary.csv', flush=True)
    return 1 if counts['failed'] or counts['cancelled'] else 0


if __name__ == '__main__':
    raise SystemExit(main())
