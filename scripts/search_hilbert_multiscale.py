"""Exhaustive 18-point paired search; resumable isolated GPU workers (Linux)."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import fcntl
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import queue
import shutil
import signal
import subprocess
import sys
import threading
import time
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.run_hilbert import DATASETS, DATASET_TARGETS

NAMES = ['ETTh1', 'ETTh2', 'ETTm1', 'ETTm2', 'Weather', 'ECL', 'Solar',
         'Exchange', 'Wind', 'ZafNoo', 'NN5', 'US_Birth', 'ILI']
MODELS = ['HilbertSVDMultiscale', 'HilbertSVDMultiscaleNoGate']


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    with tmp.open('w') as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False, default=str)
        stream.flush()
        os.fsync(stream.fileno())
    tmp.replace(path)


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(2**20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def grid_values(path):
    space = json.loads(Path(path).read_text())
    if set(space) != {'learning_rate', 'd_model', 'dropout'}:
        raise ValueError('Grid must contain learning_rate, d_model, dropout only; energy stays 0.90')
    for key, values in space.items():
        if not isinstance(values, list) or not values or len(set(values)) != len(values):
            raise ValueError('Grid values must be nonempty unique lists: ' + key)
        for value in values:
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError('Non-numeric grid value')
            if key == 'd_model' and (not isinstance(value, int) or value < 1):
                raise ValueError('d_model must be a positive integer')
            if key == 'learning_rate' and value <= 0 or key == 'dropout' and not 0 <= value < 1:
                raise ValueError('Invalid learning rate/dropout')
    keys = list(space)
    return [dict(zip(keys, values)) for values in itertools.product(*(space[k] for k in keys))]


def lengths(name, args):
    return ([36], [24, 36, 48, 60]) if name in ('NN5', 'ILI') else (args.seq_lens, args.pred_lens)


def inspect_data(names, args):
    import numpy as np
    import pandas as pd
    report = {}
    for name in names:
        key = 'Electricity' if name == 'ECL' else name
        directory, filename, loader, channels, freq, _, batch = DATASETS[key]
        path = Path(args.data_root).resolve() / directory / filename
        if not path.is_file():
            raise FileNotFoundError(f'{name}: missing {path}')
        frame = pd.read_csv(path)
        target = DATASET_TARGETS.get(key, 'OT')
        if 'date' not in frame or target not in frame or len(frame.columns) != channels + 1:
            raise ValueError(f'{name}: expected date, {channels} channels, target={target}')
        if not np.isfinite(frame.drop(columns='date').to_numpy(dtype=float)).all():
            raise ValueError(f'{name}: nonfinite data; clean missing values before experiments')
        dates = pd.to_datetime(frame['date'])
        if dates.isna().any() or not dates.is_monotonic_increasing:
            raise ValueError(f'{name}: invalid or nonmonotonic dates')
        n = len(frame)
        if loader.startswith('ETT'):
            factor = 4 if loader.startswith('ETTm') else 1
            splits = [12 * 30 * 24 * factor, 4 * 30 * 24 * factor, 4 * 30 * 24 * factor]
            if n < sum(splits):
                raise ValueError(f'{name}: incomplete ETT fixed split')
        else:
            splits = [int(n * .7), n - int(n * .7) - int(n * .2), int(n * .2)]
        for seq, pred in itertools.product(*lengths(name, args)):
            if splits[0] < seq + pred or min(splits[1:]) < pred:
                raise ValueError(f'{name}: split too short for L={seq}, H={pred}; {splits}')
        order = [c for c in frame if c not in ('date', target)] + [target]
        report[name] = dict(path=str(path), sha256=file_hash(path), rows=n, split_rows=splits,
                            channels=channels, channel_order=order, target=target, loader=loader,
                            freq=freq, batch_size=args.batch_size or batch,
                            duplicate_dates=int(dates.duplicated().sum()))
    return report


def source_files():
    files = [ROOT / 'run.py', ROOT / 'scripts/run_hilbert.py', Path(__file__).resolve()]
    for directory in ('models', 'exp', 'data_provider', 'utils', 'layers'):
        files.extend(sorted((ROOT / directory).glob('*.py')))
    return files


def make_jobs(args, report, grid):
    jobs = []
    root = Path(args.run_dir).resolve()
    run_id = root.name
    for name in args.datasets:
        info = report[name]
        for seq, pred, model in itertools.product(*lengths(name, args), MODELS):
            group = f'{name}_L{seq}_H{pred}_{model}'
            for params in grid:
                setting = (f'{group}_lr{params["learning_rate"]:g}_d{params["d_model"]}'
                           f'_drop{params["dropout"]:g}_seed{args.seed}')
                config = dict(task_name='long_term_forecast', model=model, model_id=group,
                              data=info['loader'], root_path=str(Path(info['path']).parent),
                              data_path=Path(info['path']).name, features='M', target=info['target'],
                              freq=info['freq'], seq_len=seq, label_len=seq // 2, pred_len=pred,
                              enc_in=info['channels'], dec_in=info['channels'], c_out=info['channels'],
                              embed='timeF', seasonal_patterns='Monthly', augmentation_ratio=0,
                              batch_size=info['batch_size'], channel_order=info['channel_order'],
                              phase_energy=.9, phase_init_batch_size=args.calibration_batch_size,
                              ema_scales=4, ema_betas=None, use_svd=True, use_cross_scale=True,
                              joint_chunk_size=args.joint_chunk_size,
                              train_epochs=args.epochs, patience=args.patience, grad_clip=1.,
                              weight_decay=0., lradj='cosine', random_seed=args.seed,
                              use_multi_gpu=False, use_gpu=not args.cpu, gpu_type='cuda', gpu=0,
                              use_amp=False, num_workers=args.num_workers, inverse=False,
                              resume=True, resume_save_steps=args.save_steps,
                              checkpoints=str(root / 'checkpoints'), log_dir=str(root / 'trials'),
                              basis_cache_dir=str(root / 'basis_cache'),
                              test_results_dir=str(Path(args.test_results_dir).resolve() / run_id),
                              stream_test_plot_count=args.plot_count, **params)
                jobs.append(dict(setting=setting, group=group, dataset=name, config=config))
    return jobs


def _run_worker(spec_path, phase):
    import random
    import numpy as np
    import torch
    from exp.exp_hilbert_multiscale import Exp_Hilbert_Multiscale
    spec = json.loads(Path(spec_path).read_text())
    args = SimpleNamespace(**spec['config'])
    random.seed(args.random_seed)
    np.random.seed(args.random_seed)
    torch.manual_seed(args.random_seed)
    torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', '2')))
    if args.use_gpu and not torch.cuda.is_available():
        raise RuntimeError('GPU requested but CUDA unavailable; use --cpu only for smoke tests')
    print('WORKER', phase, spec['setting'], 'torch', torch.__version__, 'CUDA_VISIBLE_DEVICES',
          os.environ.get('CUDA_VISIBLE_DEVICES'), flush=True)
    print('CONFIG', json.dumps(spec['config']), flush=True)
    experiment = Exp_Hilbert_Multiscale(args)
    if phase == 'calibrate':
        train, _ = experiment._get_data('train')
        experiment._initialize_phase_basis(train)
    elif phase == 'train':
        experiment.train(spec['setting'])
    elif phase == 'test':
        experiment.test(spec['setting'], test=1)
    else:
        raise ValueError(phase)


def worker(spec_path, phase):
    spec_path = Path(spec_path)
    # Also protect against an orphan worker after the scheduler was SIGKILLed.
    # A replacement scheduler waits, then rechecks the completion artifact.
    with (spec_path.parent / '.worker.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        spec = json.loads(spec_path.read_text())
        if phase == 'train':
            summary = spec_path.parent / 'training_summary.json'
            checkpoint = Path(spec['config']['checkpoints']) / spec['setting'] / 'checkpoint.pth'
            if summary.exists() and checkpoint.exists():
                print('Training already completed by another worker; skipped.', flush=True)
                return
        elif phase == 'test' and (spec_path.parent / 'test_summary.json').exists():
            print('Test already completed by another worker; skipped.', flush=True)
            return
        return _run_worker(str(spec_path), phase)


def run_stage(jobs, phase, args, source, root):
    slots = ['cpu'] * args.jobs_per_gpu if args.cpu else [gpu.strip() for gpu in args.gpus.split(',')
                                                        for _ in range(args.jobs_per_gpu)]
    tasks = queue.Queue()
    for job in jobs:
        summary = root / 'trials' / job['setting'] / f'{"training" if phase == "train" else "test"}_summary.json'
        if phase != 'calibrate' and summary.exists():
            if phase == 'test' or (root / 'checkpoints' / job['setting'] / 'checkpoint.pth').exists():
                continue
        tasks.put(job)
    failures, active = [], {}
    mutex, stopping = threading.Lock(), threading.Event()

    def stop(signum, _):
        stopping.set()
        print('Stopping workers; restart the same command to resume.', flush=True)
        with mutex:
            for process in active.values():
                process.terminate()

    previous = {sig: signal.signal(sig, stop) for sig in (signal.SIGTERM, signal.SIGINT)}

    def consume(slot_index, gpu):
        while not stopping.is_set():
            try:
                job = tasks.get_nowait()
            except queue.Empty:
                return
            trial = root / 'trials' / job['setting']
            trial.mkdir(parents=True, exist_ok=True)
            spec = trial / 'job.json'
            save_json(spec, job)
            env = os.environ.copy()
            env.update(CUDA_VISIBLE_DEVICES='' if gpu == 'cpu' else gpu,
                       OMP_NUM_THREADS=str(args.torch_threads), MKL_NUM_THREADS=str(args.torch_threads),
                       PYTHONUNBUFFERED='1')
            command = [sys.executable, '-u', str(source / 'scripts/search_hilbert_multiscale.py'),
                       '--worker', str(spec), '--phase', phase]
            log = trial / f'{phase}.log'
            print(f'START {phase} GPU={gpu} {job["setting"]}', flush=True)
            with log.open('a') as stream:
                stream.write(f'\n=== {time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())} {phase} ===\n')
                stream.flush()
                with mutex:
                    if stopping.is_set():
                        return
                    process = subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT, cwd=ROOT, env=env)
                    active[slot_index] = process
                code = process.wait()
                with mutex:
                    active.pop(slot_index, None)
            save_json(trial / f'{phase}_status.json', dict(returncode=code, log=str(log), finished=time.time()))
            print(f'{"DONE" if code == 0 else "FAILED"} {phase} {job["setting"]} exit={code}', flush=True)
            if code:
                with mutex:
                    failures.append(dict(setting=job['setting'], phase=phase, returncode=code, log=str(log)))
            tasks.task_done()

    try:
        with ThreadPoolExecutor(max_workers=len(slots)) as pool:
            futures = [pool.submit(consume, index, gpu) for index, gpu in enumerate(slots)]
            for future in futures:
                future.result()
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)
    if stopping.is_set():
        raise SystemExit(130)
    return failures


def select_winners(jobs, root):
    groups = {}
    for job in jobs:
        groups.setdefault(job['group'], []).append(job)
    winners, incomplete = [], []
    for group, candidates in groups.items():
        records = []
        for job in candidates:
            summary = root / 'trials' / job['setting'] / 'training_summary.json'
            checkpoint = root / 'checkpoints' / job['setting'] / 'checkpoint.pth'
            if not summary.exists() or not checkpoint.exists():
                break
            record = json.loads(summary.read_text())
            if not record.get('completed') or not math.isfinite(record['best_validation_loss']):
                break
            records.append((record['best_validation_loss'], job['setting'], job, record))
        if len(records) != len(candidates):
            incomplete.append(group)
            continue
        _, _, winner, record = min(records, key=lambda item: (item[0], item[1]))
        winners.append(winner)
        save_json(root / 'best' / (group + '.json'), dict(
            group=group, selected_by='validation MSE only', trials_completed=len(records),
            setting=winner['setting'], model=winner['config']['model'], config=winner['config'],
            validation_mse=record['best_validation_loss'], best_epoch=record['best_epoch'],
            checkpoint=record['checkpoint']))
    return winners, incomplete


def export_results(winners, root):
    rows = []
    for winner in winners:
        config = winner['config']
        train = json.loads((root / 'trials' / winner['setting'] / 'training_summary.json').read_text())
        test_file = root / 'trials' / winner['setting'] / 'test_summary.json'
        row = dict(dataset=winner['dataset'], seq_len=config['seq_len'], pred_len=config['pred_len'],
                   model=config['model'], learning_rate=config['learning_rate'], d_model=config['d_model'],
                   dropout=config['dropout'], phase_energy=.9, validation_mse=train['best_validation_loss'],
                   checkpoint=train['checkpoint'], test_completed=test_file.exists(),
                   test_mse=None, test_mae=None, inference_ms_per_sample=None,
                   parameters=train['parameters'], gpu_peak_allocated_mib=None,
                   gpu_peak_reserved_mib=None, gpu_peak_allocated_pct=None, gpu_device_used_peak_pct=None)
        if test_file.exists():
            test = json.loads(test_file.read_text())
            row.update(test_mse=test['mse'], test_mae=test['mae'])
            row.update({key: test[key] for key in ('inference_ms_per_sample', 'gpu_peak_allocated_mib',
                        'gpu_peak_reserved_mib', 'gpu_peak_allocated_pct', 'gpu_device_used_peak_pct')})
        rows.append(row)
    save_json(root / 'best_results.json', rows)
    if rows:
        tmp = root / 'best_results.csv.tmp'
        with tmp.open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        tmp.replace(root / 'best_results.csv')
    across_variants = {}
    variant_counts = {}
    for row in rows:
        key = (row['dataset'], row['seq_len'], row['pred_len'])
        variant_counts[key] = variant_counts.get(key, 0) + 1
    for row in rows:
        if variant_counts[(row['dataset'], row['seq_len'], row['pred_len'])] != len(MODELS):
            continue
        key = f'{row["dataset"]}_L{row["seq_len"]}_H{row["pred_len"]}'
        if key not in across_variants or row['validation_mse'] < across_variants[key]['validation_mse']:
            across_variants[key] = row
    save_json(root / 'best_models_by_validation.json', across_variants)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--worker')
    parser.add_argument('--phase', choices=['calibrate', 'train', 'test'])
    parser.add_argument('--run-dir', default='logs/HilbertSVDMultiscale_main')
    parser.add_argument('--data-root', default=str(ROOT / 'dataset'))
    parser.add_argument('--test-results-dir', default=str(ROOT / 'test_results'))
    parser.add_argument('--datasets', nargs='+', default=NAMES)
    parser.add_argument('--seq-lens', nargs='+', type=int, default=[96, 720])
    parser.add_argument('--pred-lens', nargs='+', type=int, default=[96, 192, 336, 720])
    parser.add_argument('--grid', default=str(ROOT / 'scripts/long_term_forecast/HilbertSVDMultiscale_grid.json'))
    parser.add_argument('--gpus', default='0')
    parser.add_argument('--jobs-per-gpu', type=int, default=2)
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--patience', type=int, default=10)
    parser.add_argument('--batch-size', type=int, default=0, help='0: dataset defaults')
    parser.add_argument('--calibration-batch-size', type=int, default=16)
    parser.add_argument('--joint-chunk-size', type=int, default=32)
    parser.add_argument('--save-steps', type=int, default=100, help='0: save each epoch only')
    parser.add_argument('--seed', type=int, default=2021)
    parser.add_argument('--num-workers', type=int, default=0)
    parser.add_argument('--torch-threads', type=int, default=2)
    parser.add_argument('--plot-count', type=int, default=5)
    parser.add_argument('--cpu', action='store_true', help='Explicitly opt into CPU smoke testing')
    parser.add_argument('--dry-run', action='store_true', help='Validate data and print plan; no GPU/training needed')
    args = parser.parse_args()
    if args.worker:
        return worker(args.worker, args.phase)
    canonical = {name.lower(): name for name in NAMES}
    canonical['electricity'] = 'ECL'
    args.datasets = [canonical[name.lower()] for name in args.datasets]
    if len(set(args.datasets)) != len(args.datasets):
        parser.error('Duplicate datasets')
    if len(set(args.seq_lens)) != len(args.seq_lens) or len(set(args.pred_lens)) != len(args.pred_lens):
        parser.error('Duplicate lookback/prediction lengths')
    if min(args.jobs_per_gpu, args.epochs, args.patience, args.calibration_batch_size,
           args.joint_chunk_size, args.torch_threads, *args.seq_lens, *args.pred_lens) < 1:
        parser.error('Positive counts/lengths required')
    if min(args.batch_size, args.num_workers, args.save_steps, args.plot_count) < 0:
        parser.error('Batch/workers/save-steps/plot-count must be nonnegative')
    gpus = [part.strip() for part in args.gpus.split(',')]
    if not args.cpu and (any(not part for part in gpus) or len(set(gpus)) != len(gpus)):
        parser.error('GPU list must be nonempty and distinct')
    grid = grid_values(args.grid)
    report = inspect_data(args.datasets, args)
    jobs = make_jobs(args, report, grid)
    print(f'PLAN: {len(jobs)} training trials; {len(jobs) // len(grid)} winners to test; '
          f'{len(grid)} combinations per model/task; energy=0.90; '
          f'slots={(1 if args.cpu else len(gpus)) * args.jobs_per_gpu}', flush=True)
    if args.dry_run:
        print(json.dumps(dict(data=report, first_job=jobs[0], last_job=jobs[-1]), indent=2))
        return
    if not args.cpu:
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError('No CUDA GPU available. Use --dry-run now and run training after attaching GPU.')
    root = Path(args.run_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    # Entire scheduling lifecycle is locked, including winner selection.
    with (root / '.scheduler.lock').open('w') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError('This run directory already has an active scheduler') from None
        hashes = {str(path.relative_to(ROOT)): file_hash(path) for path in source_files()}
        manifest = dict(jobs=jobs, data=report, grid=grid, source_hashes=hashes)
        manifest_path = root / 'manifest.json'
        source = root / 'source'
        if manifest_path.exists():
            if json.loads(manifest_path.read_text()) != manifest:
                raise ValueError('Experiment/data/code changed. Restore original configuration or use a new RUN_DIR.')
            for relative, digest in hashes.items():
                if not (source / relative).is_file() or file_hash(source / relative) != digest:
                    raise ValueError('Source snapshot changed or incomplete: ' + relative)
        else:
            for path in source_files():
                destination = source / path.relative_to(ROOT)
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, destination)
            save_json(manifest_path, manifest)
        calibrations = {}
        for job in jobs:
            calibrations.setdefault((job['dataset'], job['config']['seq_len']), job)
        failures = run_stage(list(calibrations.values()), 'calibrate', args, source, root)
        if failures:
            save_json(root / 'failures.json', failures)
            raise SystemExit('Calibration failed; see failures.json and calibrate.log; rerun to retry')
        failures += run_stage(jobs, 'train', args, source, root)
        winners, incomplete = select_winners(jobs, root)
        failures += run_stage(winners, 'test', args, source, root)
        export_results(winners, root)
        save_json(root / 'failures.json', failures)
        save_json(root / 'status.json', dict(completed=not failures and not incomplete,
                                           failed_jobs=len(failures), incomplete_groups=incomplete,
                                           training_trials=len(jobs), selected_winners=len(winners)))
        if failures or incomplete:
            raise SystemExit('Some jobs failed; see failures.json. Rerun the same command to resume/retry.')
        print('Complete. Results:', root / 'best_results.csv', flush=True)


if __name__ == '__main__':
    main()
