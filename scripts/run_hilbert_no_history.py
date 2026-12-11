"""Run a fixed snapshot of currently tested main bests with decoder history removed."""
import argparse
import copy
import csv
import fcntl
import importlib.util
import io
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import run_hilbert_multiscale_ablations as shared

MODEL_MAP = dict(zip(shared.MODELS,
                    ('HilbertSVDMultiscaleNoHistory', 'HilbertSVDMultiscaleNoHistoryNoGate')))
ADDITIONS = ('models/HilbertSVDMultiscaleNoHistory.py', 'models/HilbertSVDMultiscaleNoHistoryNoGate.py',
             'exp/exp_hilbert_no_history.py', 'scripts/run_hilbert_no_history.py',
             'scripts/run_hilbert_multiscale_ablations.py',
             'scripts/long_term_forecast/HilbertSVDMultiscale_no_history.sh')


def make_jobs(baselines, root, test_results_dir):
    jobs = []
    for baseline in baselines:
        parent = baseline['job']
        config = copy.deepcopy(parent['config'])
        setting = parent['setting'] + '_no_history'
        config.update(model=MODEL_MAP[config['model']], model_id=parent['group'] + '_no_history',
                      checkpoints=str(root / 'checkpoints'), log_dir=str(root / 'trials'),
                      basis_cache_dir=str(root / 'basis_cache'),
                      test_results_dir=str(test_results_dir / root.name), resume=True)
        jobs.append(dict(setting=setting, group=parent['group'] + '_no_history', dataset=parent['dataset'],
                         ablation='no_history', config=config, main_setting=parent['setting'],
                         baseline=dict(model=parent['config']['model'], validation_mse=baseline['validation_mse'],
                                       test=baseline['test'], checkpoint=baseline['checkpoint'])))
    return jobs


def export_results(jobs, root):
    rows = []
    for job in jobs:
        c, baseline = job['config'], job['baseline']
        trained, tested = shared.train_complete(root, job), shared.test_complete(root, job)
        trial = root / 'trials' / job['setting']
        train = shared.read_json(trial / 'training_summary.json') if trained else {}
        test = shared.read_json(trial / 'test_summary.json') if tested else {}
        full = baseline['test']
        row = dict(dataset=job['dataset'], seq_len=c['seq_len'], pred_len=c['pred_len'],
                   model=c['model'], use_gate=c['model'] == MODEL_MAP[shared.MODELS[0]],
                   decoder_history=False, decoder_input_dim=4 * c['pred_len'],
                   use_svd=c['use_svd'], use_cross_scale=c['use_cross_scale'],
                   learning_rate=c['learning_rate'], d_model=c['d_model'], dropout=c['dropout'],
                   phase_energy=c['phase_energy'], batch_size=c['batch_size'], random_seed=c['random_seed'],
                   train_completed=trained, test_completed=tested,
                   best_epoch=train.get('best_epoch'), validation_mse=train.get('best_validation_loss'),
                   test_mse=test.get('mse'), test_mae=test.get('mae'),
                   parameters=test.get('parameters', train.get('parameters')),
                   inference_ms_per_sample=test.get('inference_ms_per_sample'))
        for key in ('gpu_peak_allocated_mib', 'gpu_peak_reserved_mib',
                    'gpu_peak_allocated_pct', 'gpu_device_used_peak_pct'):
            row[key] = test.get(key)
        row.update(full_validation_mse=baseline['validation_mse'], full_test_mse=full['mse'],
                   full_test_mae=full['mae'], full_parameters=full['parameters'],
                   mse_change_vs_full=test['mse'] - full['mse'] if tested else None,
                   mse_change_pct=100 * (test['mse'] / full['mse'] - 1) if tested and full['mse'] else None,
                   mae_change_vs_full=test['mae'] - full['mae'] if tested else None,
                   main_setting=job['main_setting'], main_checkpoint=baseline['checkpoint'],
                   checkpoint=str(root / 'checkpoints' / job['setting'] / 'checkpoint.pth'))
        rows.append(row)
    shared.save_json(root / 'no_history_results.json', rows)
    if rows:
        stream = io.StringIO(newline='')
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
        shared.atomic_text(root / 'no_history_results.csv', stream.getvalue())
    return dict(total_trials=len(rows), trained=sum(r['train_completed'] for r in rows),
                tested=sum(r['test_completed'] for r in rows))


def prepare(args):
    parent, root = Path(args.main_run_dir).resolve(), Path(args.run_dir).resolve()
    if parent == root or parent in root.parents or root in parent.parents:
        raise ValueError('The new experiment must have a separate output directory')
    main_manifest = shared.read_json(parent / 'manifest.json')
    target = root / 'manifest.json'
    local_hashes = {name: shared.file_hash(ROOT / name) for name in ADDITIONS}
    if target.exists():
        manifest = shared.read_json(target)
        if manifest['main_run_dir'] != str(parent) or manifest['addition_hashes'] != local_hashes:
            raise ValueError('Parent directory or experiment implementation changed; choose a new run directory')
        if manifest['main_manifest_sha256'] != shared.file_hash(parent / 'manifest.json'):
            raise ValueError('Parent manifest changed')
        jobs = manifest['jobs']  # Never add newly selected bests during resume.
        if any(j['config']['test_results_dir'] != str(Path(args.test_results_dir).resolve() / root.name) for j in jobs):
            raise ValueError('Test results directory differs from the saved run')
    else:
        _, baselines, readiness = shared.inspect_main(parent)
        if not baselines:
            raise ValueError('No completed and tested main best is available')
        jobs = make_jobs(baselines, root, Path(args.test_results_dir).resolve())
        manifest = dict(kind='decoder raw-history removal', main_run_dir=str(parent),
                        main_manifest_sha256=shared.file_hash(parent / 'manifest.json'),
                        addition_hashes=local_hashes, original_source_hashes=main_manifest['source_hashes'],
                        selection_policy='Fixed snapshot of currently tested per-variant validation winners; fresh weights',
                        main_readiness_at_selection=readiness, jobs=jobs)
    print(f'PLAN: {len(jobs)} fixed no-history trials; {args.gpus}; '
          f'{args.jobs_per_gpu} worker(s) per GPU', flush=True)
    if args.dry_run:
        return jobs
    for name in {j['dataset'] for j in jobs}:
        data = main_manifest['data'][name]
        if shared.file_hash(data['path']) != data['sha256']:
            raise ValueError('Dataset changed: ' + name)
    for name, expected in main_manifest['source_hashes'].items():
        if shared.file_hash(parent / 'source' / name) != expected:
            raise ValueError('Parent frozen source changed: ' + name)
    if target.exists():
        for name, expected in manifest['source_hashes'].items():
            if shared.file_hash(root / 'source' / name) != expected:
                raise ValueError('No-history frozen source changed: ' + name)
        return jobs
    for name in main_manifest['source_hashes']:
        destination = root / 'source' / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(parent / 'source' / name, destination)
    for name in ADDITIONS:
        destination = root / 'source' / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / name, destination)
    # Only in this experiment's snapshot: use the new model builder while
    # retaining the exact original training, test and worker-lock code.
    worker = root / 'source/scripts/search_hilbert_multiscale.py'
    code = worker.read_text()
    original = 'from exp.exp_hilbert_multiscale import Exp_Hilbert_Multiscale'
    replacement = 'from exp.exp_hilbert_no_history import Exp_Hilbert_NoHistory as Exp_Hilbert_Multiscale'
    if code.count(original) != 1:
        raise ValueError('Unexpected frozen worker implementation')
    shared.atomic_text(worker, code.replace(original, replacement))
    manifest['worker_import_override'] = dict(original=original, replacement=replacement)
    manifest['source_hashes'] = {name: shared.file_hash(root / 'source' / name)
                                 for name in set(main_manifest['source_hashes']) | set(ADDITIONS)}
    cache = root / 'basis_cache'
    cache.mkdir(parents=True, exist_ok=True)
    for path in (parent / 'basis_cache').glob('*.pth'):
        shutil.copy2(path, cache / path.name)
    shared.save_json(root / 'main_baselines.json', baselines)
    shared.save_json(target, manifest)
    return jobs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--main-run-dir', default=str(ROOT / 'logs/HilbertSVDMultiscale_main'))
    parser.add_argument('--run-dir', default=str(ROOT / 'logs/HilbertSVDMultiscale_no_history'))
    parser.add_argument('--test-results-dir', default=str(ROOT / 'test_results'))
    parser.add_argument('--gpus', default='0,1,2')
    parser.add_argument('--jobs-per-gpu', type=int, default=1)
    parser.add_argument('--torch-threads', type=int, default=2)
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    devices = args.gpus.split(',')
    if min(args.jobs_per_gpu, args.torch_threads) < 1 or not all(d.strip() for d in devices) or len(set(devices)) != len(devices):
        parser.error('Positive concurrency and distinct nonempty GPU IDs are required')
    root = Path(args.run_dir).resolve()
    parent = Path(args.main_run_dir).resolve()
    if root == parent or root in parent.parents or parent in root.parents:
        parser.error('Run directory must be separate from main')
    if args.dry_run:
        prepare(args)
        return
    root.mkdir(parents=True, exist_ok=True)
    with (root / '.scheduler.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit('This no-history experiment is already running') from None
        jobs = prepare(args)
        args.planned_trials = len(jobs)
        # Load a private copy of the existing queue; only its report callback
        # differs. The live ablation scheduler and its files are untouched.
        spec = importlib.util.spec_from_file_location('_no_history_queue',
            root / 'source/scripts/run_hilbert_multiscale_ablations.py')
        queue = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(queue)
        queue.export_results = export_results
        failures = queue.run_jobs(jobs, root, root / 'source', args)
    if failures:
        raise SystemExit('Some no-history trials failed; inspect failures.json and rerun to resume')
    print('COMPLETE:', root / 'no_history_results.csv', flush=True)


if __name__ == '__main__':
    main()
