"""Trial-major search at L=96, plus a fixed-parameter long-context evaluation.

Uses run.py in isolated processes. Only validation MSE selects search winners.
Completed jobs are resumable; incomplete jobs restart from epoch one.
"""
import argparse
import csv
import fcntl
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.run_hilbert import DATASETS, DATASET_TARGETS, DATASET_HORIZONS, build_commands

NAMES = ['ETTh1', 'ETTh2', 'ETTm1', 'ETTm2', 'Weather', 'ECL', 'NN5',
         'Wind', 'Solar', 'Exchange', 'US_Birth', 'ZafNoo']
BASE = dict(phase_energy=0.7, d_model=64, learning_rate=0.001,
            dropout=0.1, weight_decay=0.0)


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    temp.replace(path)


def candidates(space, count, seed):
    if set(space) != set(BASE):
        raise ValueError('Search space must contain exactly: ' + ', '.join(BASE))
    for key, values in space.items():
        if not isinstance(values, list) or not values:
            raise ValueError('Empty/non-list search values: ' + key)
        for v in values:
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
                raise ValueError('Non-finite/non-numeric value: ' + key)
            valid = {'phase_energy': 0 < v <= 1, 'd_model': isinstance(v, int) and v > 0,
                     'learning_rate': v > 0, 'dropout': 0 <= v < 1, 'weight_decay': v >= 0}
            if not valid[key]:
                raise ValueError('Invalid value for ' + key)
    if math.prod(map(len, space.values())) > 100000:
        raise ValueError('Search grid too large')
    keys = sorted(space)
    grid = [dict(zip(keys, v)) for v in itertools.product(*(space[k] for k in keys))]
    random.Random(seed).shuffle(grid)
    # Always run the established baseline first, even for a custom search space.
    unique = {json.dumps(p, sort_keys=True): p for p in [BASE] + grid}
    if not 1 <= count <= len(unique):
        raise ValueError(f'trials must be between 1 and {len(unique)}')
    return list(unique.values())[:count]


def canonical(name):
    return 'Electricity' if name == 'ECL' else name


def inspect_data(names):
    import numpy as np
    import pandas as pd
    report = {}
    for name in names:
        key = canonical(name)
        directory, filename, loader, channels, *_ = DATASETS[key]
        path = ROOT / 'dataset' / directory / filename
        df = pd.read_csv(path)
        target = DATASET_TARGETS.get(key, 'OT')
        if 'date' not in df or target not in df or len(df.columns) - 1 != channels:
            raise ValueError(f'{name}: unexpected columns/target; expected {channels} channels, {target}')
        if not np.isfinite(df.drop(columns='date').to_numpy(dtype=float)).all():
            raise ValueError(f'{name}: missing or non-finite data')
        dates = pd.to_datetime(df['date'])
        if dates.isna().any() or not dates.is_monotonic_increasing:
            raise ValueError(f'{name}: invalid or unordered dates')
        duplicate_dates = int(dates.duplicated().sum())
        if duplicate_dates:
            print(f'DATA NOTE {name}: {duplicate_dates} duplicate timestamps; preserving original rows', flush=True)
        n = len(df)
        if loader.startswith('ETT'):
            scale = 4 if loader.startswith('ETTm') else 1
            split = [12*30*24*scale, 4*30*24*scale, 4*30*24*scale]
            if n < sum(split):
                raise ValueError(f'{name}: insufficient rows for standard ETT split')
        else:
            train, test = int(n*.7), int(n*.2)
            split = [train, n-train-test, test]
        report[name] = dict(path=str(path), rows=n, channels=channels, split=split,
                            duplicate_dates=duplicate_dates,
                            size=path.stat().st_size, mtime_ns=path.stat().st_mtime_ns)
    return report


def invalid_reason(split, length, horizon):
    train, val, test = split
    if train < length + horizon:
        return f'train rows={train} < seq_len+pred_len={length+horizon}'
    if min(val, test) < horizon:
        return f'validation/test rows={val}/{test} < pred_len={horizon}'
    return None


def plan_jobs(args, planned, data):
    jobs = []
    # Long contexts use exactly BASE, without looking at validation/test scores.
    stages = []
    if args.mode in ('all', 'long'):
        stages += [('long', 0, length, BASE) for length in args.long_lengths]
    if args.mode in ('all', 'search'):
        stages += [('search', trial, 96, params) for trial, params in enumerate(planned)]
    for stage, trial, length, params in stages:
        for name in args.datasets:
            horizons = args.pred_lens or DATASET_HORIZONS.get(canonical(name), [96, 192, 336, 720])
            for horizon in horizons:
                reason = invalid_reason(data[name]['split'], length, horizon)
                if reason and stage == 'search':
                    raise ValueError(f'{name} L96 H{horizon}: {reason}')
                jobs.append(dict(id=f'{stage}_t{trial:02d}_{name}_L{length}_H{horizon}',
                                 stage=stage, trial=trial, dataset=name, seq_len=length,
                                 pred_len=horizon, parameters=params, skip_reason=reason))
    return jobs


def study_name(output):
    # Separate output directories with the same basename must not share artifacts.
    return output.name + '_' + hashlib.sha256(str(output.resolve()).encode()).hexdigest()[:8]


def save_study_json(output, filename, value):
    save_json(output / filename, value)
    for root in ('logs', 'test_results'):
        save_json(ROOT / root / 'HilbertSVDDirect' / study_name(output) / filename, value)


def artifact_dirs(output, job):
    p = job['parameters']
    group = (f"{job['stage']}_t{job['trial']:02d}_energy{p['phase_energy']}"
             f"_dm{p['d_model']}_lr{p['learning_rate']}_drop{p['dropout']}_wd{p['weight_decay']}")
    relative = Path('HilbertSVDDirect') / study_name(output) / job['dataset'] / group / (
        f"L{job['seq_len']}_H{job['pred_len']}")
    return dict(logs=ROOT / 'logs' / relative, test_results=ROOT / 'test_results' / relative)


def command_for(args, job, directory, artifacts):
    env = dict(MODEL='HilbertSVDDirect', SEQ_LEN=str(job['seq_len']), LABEL_LEN='48',
               TRAIN_EPOCHS=str(args.epochs), PATIENCE=str(args.patience), GPU=str(args.gpu),
               RANDOM_SEED=str(args.seed), TORCH_THREADS=str(args.threads), NUM_WORKERS='0',
               CHECKPOINTS=str(directory / 'checkpoints'), LOG_DIR=str(artifacts['logs'] / 'train'),
               DES=job['id'])
    env.update({k.upper(): str(v) for k, v in job['parameters'].items()})
    cmd = build_commands(canonical(job['dataset']), [job['pred_len']], env=env)[0]
    return cmd + ['--results_dir', str(artifacts['test_results'] / 'metrics'),
                  '--test_results_dir', str(artifacts['test_results'] / 'plots'), '--metrics_only']


def run_job(args, job, output, test=False):
    import numpy as np
    directory = output / 'jobs' / job['id']
    directory.mkdir(parents=True, exist_ok=True)
    artifacts = artifact_dirs(output, job)
    for path in artifacts.values():
        path.mkdir(parents=True, exist_ok=True)
        save_json(path / 'config.json', dict(job=job, epochs=args.epochs, patience=args.patience,
                                           seed=args.seed, study=str(output)))
    status_path = directory / ('test.json' if test else 'status.json')

    def save_status(result):
        save_json(status_path, result)
        for path in artifacts.values():
            save_json(path / status_path.name, result)

    if status_path.exists():
        old = json.loads(status_path.read_text())
        if old['status'] == 'complete' and Path(old['checkpoint']).exists():
            if not test or Path(old['metrics_path']).exists():
                print('RESUME', job['id'], 'test' if test else 'train', flush=True)
                return old
    result = {**job, 'status': 'running', 'log_dir': str(artifacts['logs']),
              'test_results_dir': str(artifacts['test_results'])}
    if job['skip_reason']:
        result['status'] = 'skipped'
        save_status(result)
        print('SKIP', job['id'], job['skip_reason'], flush=True)
        return result
    cmd = command_for(args, job, directory, artifacts)
    if test:
        cmd[cmd.index('--is_training') + 1] = '0'
        cmd[cmd.index('--log_dir') + 1] = str(artifacts['logs'] / 'test')
    elif job['stage'] == 'search':
        cmd.append('--skip_test')
    save_json(directory / ('test_command.json' if test else 'command.json'), cmd)
    save_json(artifacts['logs'] / ('test_command.json' if test else 'command.json'), cmd)
    save_status(result)
    started = time.monotonic()
    print('START', job['id'], 'test' if test else 'train', 'logs:', artifacts['logs'], flush=True)
    try:
        # run.py redirects detailed output into logs; capture import/startup failures too.
        with (artifacts['logs'] / ('test_launch.log' if test else 'launch.log')).open('w') as log:
            subprocess.run(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
        summaries = list((directory / 'checkpoints').glob('*/training_summary.json'))
        if len(summaries) != 1:
            raise RuntimeError(f'Expected one training summary, found {len(summaries)}')
        summary = json.loads(summaries[0].read_text())
        save_json(artifacts['logs'] / 'training_summary.json', summary)
        score = float(summary['best_validation_loss'])
        if not math.isfinite(score):
            raise ValueError('Non-finite validation MSE')
        result.update(status='complete', validation_mse=score, best_epoch=summary['best_epoch'],
                      epochs_completed=summary['epochs_completed'], checkpoint=summary['checkpoint'])
        if test or job['stage'] == 'long':
            path = artifacts['test_results'] / 'metrics' / summary['setting'] / 'metrics.npy'
            values = np.load(path).tolist()
            if not np.isfinite(values[:3]).all():
                raise ValueError('Non-finite MAE/MSE/RMSE')
            result.update(metrics_path=str(path), **dict(zip(
                ['test_mae', 'test_mse', 'test_rmse', 'test_mape', 'test_mspe'],
                [v if math.isfinite(v) else None for v in values])))
            shutil.copy2(path, artifacts['test_results'] / 'metrics.npy')
            save_json(artifacts['test_results'] / 'metrics.json', {
                key: result[key] for key in ('test_mae', 'test_mse', 'test_rmse', 'test_mape', 'test_mspe')})
        print('DONE', job['id'], f'val={score:.7f}',
              'test_mse=' + str(result.get('test_mse', 'not evaluated')), flush=True)
    except Exception as error:
        result.update(status='failed', error=f'{type(error).__name__}: {error}')
        print('FAILED', job['id'], result['error'], flush=True)
    result['seconds'] = round(time.monotonic() - started, 3)
    save_status(result)
    return result


def summarize(output, rows):
    fields = ['id', 'stage', 'trial', 'dataset', 'seq_len', 'pred_len', 'status',
              'validation_mse', 'best_epoch', 'epochs_completed', 'test_mse', 'test_mae',
              'test_rmse', 'test_mape', 'test_mspe', 'seconds', 'skip_reason', 'error',
              'parameters', 'checkpoint', 'log_dir', 'test_results_dir']
    temp = output / 'summary.csv.tmp'
    with temp.open('w', newline='') as f:
        writer = csv.DictWriter(f, fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows({**r, 'parameters': json.dumps(r['parameters'], sort_keys=True)} for r in rows)
    temp.replace(output / 'summary.csv')
    for root in ('logs', 'test_results'):
        target = ROOT / root / 'HilbertSVDDirect' / study_name(output)
        target.mkdir(parents=True, exist_ok=True)
        shutil.copy2(output / 'summary.csv', target / 'summary.csv.tmp')
        (target / 'summary.csv.tmp').replace(target / 'summary.csv')


def select_winners(rows, trial_count):
    groups = {}
    for row in rows:
        if row['stage'] == 'search':
            groups.setdefault((row['dataset'], row['pred_len']), []).append(row)
    winners = []
    for key, group in groups.items():
        complete = [r for r in group if r['status'] == 'complete']
        # A failed candidate must not silently produce a claimed final winner.
        if len(complete) == trial_count:
            winners.append(min(complete, key=lambda r: (r['validation_mse'], r['trial'])))
        else:
            print('INCOMPLETE SEARCH', key, f'{len(complete)}/{trial_count}; resume to retry', flush=True)
    return winners


def environment(gpu):
    import importlib.metadata
    import torch
    from exp.exp_long_term_forecasting import Exp_Long_Term_Forecast  # dependency check
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable; refusing a silent CPU fallback')
    torch.cuda.set_device(gpu)
    x = torch.randn(2, 96, 7, device=f'cuda:{gpu}', requires_grad=True)
    torch.fft.fft(x, dim=1).abs().mean().backward()
    return dict(python=sys.executable, version=sys.version, gpu=torch.cuda.get_device_name(gpu),
                cuda=torch.version.cuda, packages={p: importlib.metadata.version(p) for p in
                ['torch', 'numpy', 'pandas', 'scipy', 'scikit-learn', 'matplotlib', 'tqdm']})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--trials', type=int, default=12)
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--patience', type=int, default=10)
    parser.add_argument('--seed', type=int, default=2021)
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--datasets', nargs='+', choices=NAMES, default=NAMES)
    parser.add_argument('--pred-lens', nargs='+', type=int)
    parser.add_argument('--long-lengths', nargs='+', type=int, choices=[192, 336, 720], default=[192, 336, 720])
    parser.add_argument('--mode', choices=['all', 'search', 'long'], default='all')
    parser.add_argument('--space', type=Path, default=ROOT / 'scripts/long_term_forecast/HilbertSVDDirect_search.json')
    parser.add_argument('--output', type=Path, default=ROOT / 'search_results/HilbertSVDDirect_all')
    parser.add_argument('--check-only', action='store_true', help='Validate environment/data and save plan; no training')
    args = parser.parse_args()
    if min(args.trials, args.epochs, args.patience, args.threads) < 1 or (
            args.pred_lens and min(args.pred_lens) < 1):
        parser.error('counts and lengths must be positive')
    if len(set(args.datasets)) != len(args.datasets) or len(set(args.long_lengths)) != len(args.long_lengths):
        parser.error('duplicate datasets/lengths')
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    lock = (output / 'runner.lock').open('a+')
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        parser.error('Another runner already owns this output directory')
    lock.seek(0)
    lock.truncate()
    lock.write(str(os.getpid()) + '\n')
    lock.flush()
    env = environment(args.gpu)
    print('ENVIRONMENT', json.dumps(env, ensure_ascii=False), flush=True)
    data = inspect_data(args.datasets)
    planned = candidates(json.loads(args.space.read_text()), args.trials, args.seed)
    jobs = plan_jobs(args, planned, data)
    source_paths = ['run.py', 'models/HilbertSVDDirect.py', 'scripts/search_hilbert_direct.py',
                    'scripts/run_hilbert.py', 'exp/exp_basic.py', 'exp/exp_long_term_forecasting.py',
                    'data_provider/data_loader.py', 'data_provider/data_factory.py', 'utils/tools.py',
                    'utils/timefeatures.py', 'utils/experiment_setting.py', 'utils/hilbert_runtime.py']
    config = dict(epochs=args.epochs, patience=args.patience, seed=args.seed, threads=args.threads,
                  jobs=jobs, data=data, environment=env, source_hashes={p: hashlib.sha256(
                      (ROOT / p).read_bytes()).hexdigest() for p in source_paths})
    manifest = output / 'plan.json'
    if manifest.exists() and json.loads(manifest.read_text()) != config:
        parser.error('Configuration/code/data/environment changed; choose a new --output directory')
    save_json(manifest, config)
    save_json(output / 'environment.json', env)
    for root in ('logs', 'test_results'):
        target = ROOT / root / 'HilbertSVDDirect' / study_name(output)
        save_json(target / 'plan.json', config)
        save_json(target / 'environment.json', env)
        print(root + ':', target, flush=True)
    skipped = sum(bool(j['skip_reason']) for j in jobs)
    print(f'PLAN: {len(jobs)-skipped} training jobs, {skipped} skipped; output={output}', flush=True)
    print('Order: fixed long contexts first; then each L96 candidate across ALL datasets/horizons.', flush=True)
    for job in jobs:
        if job['skip_reason']:
            print('INFEASIBLE', job['id'], job['skip_reason'], flush=True)
    if args.check_only:
        return
    rows = []
    for index, job in enumerate(jobs):
        print(f'PROGRESS {index+1}/{len(jobs)}', flush=True)
        rows.append(run_job(args, job, output))
        summarize(output, rows)
    winners = select_winners(rows, len(planned))
    save_study_json(output, 'best_by_dataset_horizon.json', winners)
    tested = []
    for winner in winners:
        result = run_job(args, winner, output, test=True)
        tested.append(result)
        merged = [next((t for t in tested if t['id'] == r['id']), r) for r in rows]
        summarize(output, merged)
        save_study_json(output, 'best_test_results.json', tested)
    failed = [r for r in rows + tested if r['status'] == 'failed']
    print(f'FINISHED: failed={len(failed)}, skipped={skipped}; see summary.csv', flush=True)
    if failed:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
