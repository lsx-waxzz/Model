"""Run 10/01/00 ablations at each gate variant's own validation-selected settings.

Each group is released once all its candidates and its winning test finish.
Workers execute a copy of the parent's frozen forecasting source, start fresh,
and train then test in the same GPU slot. Reinvocation resumes partial trials.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, wait
import copy
import csv
import fcntl
import hashlib
import io
import json
import math
import os
from pathlib import Path
import queue
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
VARIANTS = {'10': (True, False), '01': (False, True), '00': (False, False)}
MODELS = ('HilbertSVDMultiscale', 'HilbertSVDMultiscaleNoGate')


def read_json(path):
    return json.loads(Path(path).read_text())


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(2**20), b''):
            digest.update(block)
    return digest.hexdigest()


def atomic_text(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix='.' + path.name + '.', dir=path.parent)
    try:
        with os.fdopen(fd, 'w') as stream:
            stream.write(value)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def save_json(path, value):
    atomic_text(path, json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')


def scheduler_running(root):
    path = Path(root) / '.scheduler.lock'
    if not path.exists():
        return False
    with path.open('r') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
            return False
        except BlockingIOError:
            return True


def inspect_main(root):
    """Recompute per-variant winners from validation, not across gate variants."""
    root = Path(root)
    manifest = read_json(root / 'manifest.json')
    plan_path = root / 'execution_plan.json'
    excluded = set(read_json(plan_path)['excluded_seq_lens']) if plan_path.exists() else set()
    groups = {}
    for job in manifest['jobs']:
        config = job['config']
        if config['seq_len'] in excluded:
            continue
        if config['model'] not in MODELS or not config['use_svd'] or not config['use_cross_scale']:
            raise ValueError('Parent must be the full (11) multiscale main experiment')
        if config['phase_energy'] != .9:
            raise ValueError('Main experiment phase_energy must be 0.90')
        groups.setdefault(job['group'], []).append(job)
    if not groups:
        raise ValueError('No eligible main-experiment groups')
    variants_per_task = {}
    for candidates in groups.values():
        job = candidates[0]
        c = job['config']
        variants_per_task.setdefault((job['dataset'], c['seq_len'], c['pred_len']), set()).add(c['model'])
    if any(models != set(MODELS) for models in variants_per_task.values()):
        raise ValueError('Both gate variants are required for every dataset/L/H')
    ready, pending = [], []
    complete_trials = 0
    for group, candidates in groups.items():
        records = []
        for job in candidates:
            path = root / 'trials' / job['setting'] / 'training_summary.json'
            if path.exists():
                record = read_json(path)
                if record.get('completed') and math.isfinite(record['best_validation_loss']):
                    records.append((record['best_validation_loss'], job['setting'], job, record))
        complete_trials += len(records)
        if len(records) != len(candidates):
            pending.append(dict(group=group, reason='unfinished candidates',
                                completed=len(records), total=len(candidates)))
            continue
        _, _, winner, train = min(records, key=lambda item: (item[0], item[1]))
        best_path = root / 'best' / (group + '.json')
        test_path = root / 'trials' / winner['setting'] / 'test_summary.json'
        checkpoint = root / 'checkpoints' / winner['setting'] / 'checkpoint.pth'
        if not best_path.exists() or not test_path.exists() or not checkpoint.is_file():
            pending.append(dict(group=group, reason='winner best/checkpoint/test missing'))
            continue
        best, test = read_json(best_path), read_json(test_path)
        if best['setting'] != winner['setting'] or best['config'] != winner['config']:
            raise ValueError('Recorded best differs from validation-selected candidate: ' + group)
        if best['validation_mse'] != train['best_validation_loss']:
            raise ValueError('Recorded best validation score mismatch: ' + group)
        if test.get('setting') != winner['setting'] or not all(math.isfinite(test[k]) for k in ('mse', 'mae')):
            raise ValueError('Invalid main winner test summary: ' + group)
        ready.append(dict(job=winner, validation_mse=train['best_validation_loss'],
                          best_epoch=train['best_epoch'], test=test, checkpoint=str(checkpoint.resolve())))
    status_path = root / 'status.json'
    status_complete = status_path.exists() and read_json(status_path).get('completed') is True
    running = scheduler_running(root)
    return manifest, ready, dict(
        main_run_dir=str(root.resolve()), main_running=running, main_status_complete=status_complete,
        ready=not running and status_complete and not pending,
        all_groups_released=not pending,
        completed_training_trials=complete_trials,
        total_training_trials=sum(map(len, groups.values())),
        ready_baselines=len(ready), total_baselines=len(groups),
        planned_ablation_trials=len(groups) * len(VARIANTS), excluded_seq_lens=sorted(excluded),
        pending_groups=pending)


def make_jobs(baselines, root, test_results_dir):
    jobs = []
    root, test_results_dir = Path(root).resolve(), Path(test_results_dir).resolve()
    for baseline in baselines:
        parent = baseline['job']
        for code, (svd, cross) in VARIANTS.items():
            config = copy.deepcopy(parent['config'])
            setting = parent['setting'] + '_ab' + code
            # Only the two requested scientific switches change. All other
            # updates are artifact destinations/identifiers, not hyperparams.
            config.update(use_svd=svd, use_cross_scale=cross, model_id=parent['group'] + '_ab' + code,
                          checkpoints=str(root / 'checkpoints'), log_dir=str(root / 'trials'),
                          basis_cache_dir=str(root / 'basis_cache'),
                          test_results_dir=str(test_results_dir / root.name), resume=True)
            if config['test_results_dir'] == parent['config']['test_results_dir']:
                raise ValueError('Ablation plots must use a separate destination from the main experiment')
            jobs.append(dict(setting=setting, group=parent['group'] + '_ab' + code,
                             dataset=parent['dataset'], ablation=code, config=config,
                             main_setting=parent['setting'], main_group=parent['group'],
                             baseline=dict(validation_mse=baseline['validation_mse'],
                                           best_epoch=baseline['best_epoch'], test=baseline['test'],
                                           checkpoint=baseline['checkpoint'])))
    return jobs


def train_complete(root, job):
    path = root / 'trials' / job['setting'] / 'training_summary.json'
    return (path.exists() and read_json(path).get('completed') is True and
            (root / 'checkpoints' / job['setting'] / 'checkpoint.pth').is_file())


def test_complete(root, job):
    path = root / 'trials' / job['setting'] / 'test_summary.json'
    if not path.exists():
        return False
    summary = read_json(path)
    return summary.get('setting') == job['setting'] and all(math.isfinite(summary[k]) for k in ('mse', 'mae'))


def export_results(jobs, root):
    rows = []
    for job in jobs:
        c, baseline = job['config'], job['baseline']
        trial = root / 'trials' / job['setting']
        trained, tested = train_complete(root, job), test_complete(root, job)
        train = read_json(trial / 'training_summary.json') if trained else {}
        test = read_json(trial / 'test_summary.json') if tested else {}
        full = baseline['test']
        row = dict(dataset=job['dataset'], seq_len=c['seq_len'], pred_len=c['pred_len'],
                   model=c['model'], use_gate=c['model'] == MODELS[0], ablation=job['ablation'],
                   use_svd=c['use_svd'], use_cross_scale=c['use_cross_scale'],
                   learning_rate=c['learning_rate'], d_model=c['d_model'], dropout=c['dropout'],
                   phase_energy=c['phase_energy'], batch_size=c['batch_size'], random_seed=c['random_seed'],
                   train_completed=trained, test_completed=tested, best_epoch=train.get('best_epoch'),
                   validation_mse=train.get('best_validation_loss'), test_mse=test.get('mse'),
                   test_mae=test.get('mae'), parameters=test.get('parameters', train.get('parameters')),
                   inference_ms_per_sample=test.get('inference_ms_per_sample'))
        for key in ('gpu_peak_allocated_mib', 'gpu_peak_reserved_mib',
                    'gpu_peak_allocated_pct', 'gpu_device_used_peak_pct'):
            row[key] = test.get(key)
        row.update(full_validation_mse=baseline['validation_mse'], full_test_mse=full['mse'],
                   full_test_mae=full['mae'], full_parameters=full['parameters'],
                   mse_change_vs_full=test['mse'] - full['mse'] if tested else None,
                   mae_change_vs_full=test['mae'] - full['mae'] if tested else None,
                   main_setting=job['main_setting'], main_checkpoint=baseline['checkpoint'],
                   checkpoint=str(root / 'checkpoints' / job['setting'] / 'checkpoint.pth'))
        rows.append(row)
    save_json(root / 'ablation_results.json', rows)
    if rows:
        stream = io.StringIO(newline='')
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
        atomic_text(root / 'ablation_results.csv', stream.getvalue())
    return dict(total_trials=len(rows), trained=sum(r['train_completed'] for r in rows),
                tested=sum(r['test_completed'] for r in rows))


def run_jobs(jobs, root, source, args, refresh=None):
    """One slot performs train -> test before consuming its next fixed trial."""
    tasks = queue.Queue()
    for job in jobs:
        if not (train_complete(root, job) and test_complete(root, job)):
            tasks.put(job)
    slots = [gpu.strip() for gpu in args.gpus.split(',') for _ in range(args.jobs_per_gpu)]
    active, failures = {}, []
    mutex, stopping = threading.RLock(), threading.Event()
    released = {job['setting'] for job in jobs}
    discovery_complete = threading.Event()
    if refresh is None:
        discovery_complete.set()

    def publish():
        with mutex:
            counts = export_results(jobs, root)
            save_json(root / 'status.json', dict(**counts,
                completed=discovery_complete.is_set() and counts['trained'] == counts['tested'] == len(jobs)
                          and not failures and not stopping.is_set(),
                all_groups_released=discovery_complete.is_set(),
                planned_trials=getattr(args, 'planned_trials', len(jobs)),
                interrupted=stopping.is_set(), failed_jobs=len(failures),
                active=[dict(slot=slot, pid=item['process'].pid, setting=item['setting'],
                             phase=item['phase'], gpu=item['gpu']) for slot, item in active.items()]))
            save_json(root / 'failures.json', failures)

    def stop(signum, frame):
        stopping.set()
        with mutex:
            for item in active.values():
                item['process'].terminate()
        print('Stopping ablation workers; rerun the same command to resume.', flush=True)

    previous = {sig: signal.signal(sig, stop) for sig in (signal.SIGINT, signal.SIGTERM)}

    def consume(slot, gpu):
        while not stopping.is_set():
            try:
                job = tasks.get(timeout=.5)
            except queue.Empty:
                if discovery_complete.is_set():
                    return
                continue
            try:
                trial = root / 'trials' / job['setting']
                trial.mkdir(parents=True, exist_ok=True)
                save_json(trial / 'job.json', job)
                for phase in ('train', 'test'):
                    done = train_complete(root, job) if phase == 'train' else test_complete(root, job)
                    if done:
                        continue
                    if stopping.is_set():
                        break
                    log = trial / (phase + '.log')
                    env = os.environ.copy()
                    env.update(CUDA_VISIBLE_DEVICES=gpu if job['config']['use_gpu'] else '',
                               OMP_NUM_THREADS=str(args.torch_threads),
                               MKL_NUM_THREADS=str(args.torch_threads), PYTHONUNBUFFERED='1')
                    command = [sys.executable, '-u', str(source / 'scripts/search_hilbert_multiscale.py'),
                               '--worker', str(trial / 'job.json'), '--phase', phase]
                    with log.open('a') as stream:
                        stream.write(f'\n=== ABLATION {job["ablation"]} {phase} {time.time()} ===\n')
                        stream.flush()
                        with mutex:
                            if stopping.is_set():
                                break
                            process = subprocess.Popen(command, cwd=source, env=env,
                                stdout=stream, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
                            active[slot] = dict(process=process, setting=job['setting'], phase=phase, gpu=gpu)
                        print(f'START {phase} GPU={gpu} {job["setting"]}', flush=True)
                        code = process.wait()
                    with mutex:
                        active.pop(slot, None)
                    success = code == 0 and (train_complete(root, job) if phase == 'train' else test_complete(root, job))
                    save_json(trial / (phase + '_status.json'), dict(returncode=code, completed=success,
                                                                   log=str(log), finished=time.time()))
                    print(f'{"DONE" if success else "FAILED"} {phase} {job["setting"]} exit={code}', flush=True)
                    if not success:
                        with mutex:
                            failures.append(dict(setting=job['setting'], phase=phase, returncode=code, log=str(log)))
                        publish()
                        break
                    publish()
            except Exception as error:
                with mutex:
                    failures.append(dict(setting=job['setting'], error=repr(error)))
                print('FAILED', job['setting'], repr(error), flush=True)
                publish()
            finally:
                tasks.task_done()

    try:
        publish()
        with ThreadPoolExecutor(max_workers=len(slots)) as pool:
            futures = [pool.submit(consume, index, gpu) for index, gpu in enumerate(slots)]
            next_poll = 0.
            try:
                while refresh is not None and not discovery_complete.is_set() and not stopping.is_set():
                    if time.monotonic() >= next_poll:
                        updated, all_released = refresh()
                        with mutex:
                            for job in updated:
                                if job['setting'] not in released:
                                    released.add(job['setting'])
                                    jobs.append(job)
                                    if not (train_complete(root, job) and test_complete(root, job)):
                                        tasks.put(job)
                                    print('RELEASE', job['setting'], flush=True)
                            if all_released:
                                discovery_complete.set()
                        publish()
                        next_poll = time.monotonic() + args.poll_interval
                    wait(futures, timeout=min(1., max(0., next_poll - time.monotonic())))
                    for future in futures:
                        if future.done():
                            future.result()
            except BaseException:
                stop(None, None)
                raise
            for future in futures:
                future.result()
        publish()
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)
    if stopping.is_set():
        raise SystemExit(130)
    return failures


def append_released_jobs(root, baselines, candidates):
    """Persist new groups before scheduling; previously released configs cannot change."""
    path = root / 'manifest.json'
    manifest = read_json(path)
    by_setting = {job['setting']: job for job in candidates}
    old = {job['setting']: job for job in manifest['jobs']}
    for setting, job in old.items():
        if by_setting.get(setting) != job:
            raise ValueError('Previously released best/config disappeared or changed: ' + setting)
    new = [job for job in candidates if job['setting'] not in old]
    if new:
        manifest['jobs'].extend(new)
        save_json(root / 'main_baselines.json', baselines)
        save_json(path, manifest)
    return manifest['jobs']


def refresh_groups(args, expected_manifest_hash, expected_plan_hash):
    parent, root = Path(args.main_run_dir).resolve(), Path(args.run_dir).resolve()
    if file_hash(parent / 'manifest.json') != expected_manifest_hash:
        raise ValueError('Main manifest changed during ablation scheduling')
    plan = parent / 'execution_plan.json'
    if (file_hash(plan) if plan.exists() else None) != expected_plan_hash:
        raise ValueError('Main cancellation plan changed during ablation scheduling')
    _, baselines, readiness = inspect_main(parent)
    candidates = make_jobs(baselines, root, args.test_results_dir)
    jobs = append_released_jobs(root, baselines, candidates)
    save_json(root / 'main_readiness.json', readiness)
    print(f'GROUP CHECK: best_tested={readiness["ready_baselines"]}/{readiness["total_baselines"]}; '
          f'released_ablations={len(jobs)}/{readiness["planned_ablation_trials"]}; '
          f'main_running={readiness["main_running"]}', flush=True)
    return jobs, readiness['all_groups_released']


def prepare_run(args, main_manifest, baselines, jobs):
    root, parent = Path(args.run_dir).resolve(), Path(args.main_run_dir).resolve()
    hashes = main_manifest['source_hashes']
    # Verify actual inputs before capturing a new run or resuming an old one.
    for relative, expected in hashes.items():
        if file_hash(parent / 'source' / relative) != expected:
            raise ValueError('Parent frozen source changed: ' + relative)
    for name, data in main_manifest['data'].items():
        if file_hash(data['path']) != data['sha256']:
            raise ValueError('Dataset changed since main experiment: ' + name)
    drivers = [Path(__file__).resolve(), ROOT / 'scripts/long_term_forecast/HilbertSVDMultiscale_ablation.sh']
    plan = parent / 'execution_plan.json'
    manifest = dict(kind='HilbertSVD multiscale fixed-hyperparameter ablations',
        scheduling_policy='release each group after its validation winner test completes',
        main_run_dir=str(parent), main_manifest_sha256=file_hash(parent / 'manifest.json'),
        main_execution_plan_sha256=file_hash(plan) if plan.exists() else None,
        selection_policy='Each gate variant uses its own full-model validation-MSE winner; fresh initialization',
        variants={code: dict(use_svd=flags[0], use_cross_scale=flags[1]) for code, flags in VARIANTS.items()},
        jobs=jobs, source_hashes=hashes,
        driver_hashes={str(path.relative_to(ROOT)): file_hash(path) for path in drivers})
    target = root / 'manifest.json'
    if target.exists():
        previous_manifest = read_json(target)
        if ({k: v for k, v in previous_manifest.items() if k != 'jobs'} !=
                {k: v for k, v in manifest.items() if k != 'jobs'}):
            raise ValueError('Main winners, data, scope or ablation driver changed; use a new ABLATION_RUN_DIR')
        for relative, expected in hashes.items():
            if file_hash(root / 'source' / relative) != expected:
                raise ValueError('Ablation frozen source changed: ' + relative)
        return append_released_jobs(root, baselines, jobs)
    for relative in hashes:
        destination = root / 'source' / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(parent / 'source' / relative, destination)
    for path in drivers:
        destination = root / 'driver_snapshot' / path.relative_to(ROOT)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, destination)
    # Reuse only offline training-history calibration, never learned weights.
    cache = root / 'basis_cache'
    cache.mkdir(parents=True, exist_ok=True)
    for path in (parent / 'basis_cache').glob('*.pth'):
        shutil.copy2(path, cache / path.name)
    save_json(root / 'main_baselines.json', baselines)
    save_json(target, manifest)
    return jobs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--main-run-dir', default=str(ROOT / 'logs/HilbertSVDMultiscale_main'))
    parser.add_argument('--run-dir', default=str(ROOT / 'logs/HilbertSVDMultiscale_ablation'))
    parser.add_argument('--test-results-dir', default=str(ROOT / 'test_results'))
    parser.add_argument('--gpus', default='0,1')
    parser.add_argument('--jobs-per-gpu', type=int, default=6)
    parser.add_argument('--torch-threads', type=int, default=2)
    parser.add_argument('--wait-for-main', action='store_true',
                        help='Compatibility flag: group-wise polling is now the default')
    parser.add_argument('--poll-interval', type=float, default=60., help='Read-only wait check interval in seconds')
    parser.add_argument('--dry-run', action='store_true', help='Read-only readiness/plan check; never trains')
    args = parser.parse_args()
    if min(args.jobs_per_gpu, args.torch_threads) < 1:
        parser.error('Concurrency and CPU thread count must be positive')
    if not math.isfinite(args.poll_interval) or args.poll_interval < 1:
        parser.error('Poll interval must be finite and at least one second')
    gpus = [gpu.strip() for gpu in args.gpus.split(',')]
    if not all(gpus) or len(gpus) != len(set(gpus)):
        parser.error('GPU identifiers must be distinct and nonempty')
    parent, root = Path(args.main_run_dir).resolve(), Path(args.run_dir).resolve()
    if parent == root or parent in root.parents or root in parent.parents:
        parser.error('Ablation run directory must be separate from the main experiment')
    manifest, baselines, readiness = inspect_main(parent)
    print(json.dumps(readiness, indent=2, ensure_ascii=False), flush=True)
    print(f'PLAN: {readiness["total_baselines"]} baseline winners x 3 = '
          f'{readiness["planned_ablation_trials"]} ablation train/test trials; '
          f'{len(gpus)} GPUs x {args.jobs_per_gpu} slots', flush=True)
    if args.dry_run:
        return
    # Only lock this ablation run; the parent is allowed to continue/restart.
    root.mkdir(parents=True, exist_ok=True)
    with (root / '.scheduler.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit('An ablation scheduler is already running in this directory') from None
        manifest, baselines, readiness = inspect_main(parent)
        jobs = make_jobs(baselines, root, args.test_results_dir)
        jobs = prepare_run(args, manifest, baselines, jobs)
        frozen = read_json(root / 'manifest.json')
        args.planned_trials = readiness['planned_ablation_trials']
        print('GROUP-WISE MODE: released groups run now; unfinished groups are polled. '
              'Ablation GPU slots are additional to main-experiment slots.', flush=True)
        failures = run_jobs(jobs, root, root / 'source', args,
            refresh=lambda: refresh_groups(args, frozen['main_manifest_sha256'],
                                            frozen['main_execution_plan_sha256']))
    if failures:
        raise SystemExit('Some ablation trials failed. See failures.json; rerun the same command to resume/retry.')
    print('Ablations complete:', root / 'ablation_results.csv', flush=True)


if __name__ == '__main__':
    main()
