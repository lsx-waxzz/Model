"""Resume a frozen experiment with an explicit operational cancellation plan.

The manifest, model code and trial configurations remain immutable. Existing
workers are prioritized so the frozen worker lock adopts their completion
without restarting their training.
"""
import argparse
import fcntl
import hashlib
import importlib.util
import json
from pathlib import Path
import sys


def select_jobs(manifest, plan):
    excluded = set(plan['excluded_seq_lens'])
    jobs = [job for job in manifest['jobs'] if job['config']['seq_len'] not in excluded]
    inherited = {item['setting']: i for i, item in enumerate(plan.get('inherited_workers', []))}
    # These unfinished candidates go first: the original worker's lock keeps
    # replacement workers waiting until the original training has completed.
    return sorted(jobs, key=lambda job: inherited.get(job['setting'], len(inherited)))


def validate_source(root, manifest):
    for relative, expected in manifest['source_hashes'].items():
        source = root / 'source' / relative
        if not source.is_file() or hashlib.sha256(source.read_bytes()).hexdigest() != expected:
            raise ValueError('Frozen source changed: ' + relative)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', required=True)
    parser.add_argument('--gpus', default='0')
    parser.add_argument('--jobs-per-gpu', type=int, default=2)
    parser.add_argument('--torch-threads', type=int, default=2)
    parser.add_argument('--cpu', action='store_true')
    parser.add_argument('--wait-for-lock', action='store_true')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    if min(args.jobs_per_gpu, args.torch_threads) < 1:
        parser.error('Parallelism and thread count must be positive')
    gpus = [gpu.strip() for gpu in args.gpus.split(',')]
    if not all(gpus) or len(set(gpus)) != len(gpus):
        parser.error('GPU identifiers must be distinct and nonempty')
    root = Path(args.run_dir).resolve()
    manifest = json.loads((root / 'manifest.json').read_text())
    plan = json.loads((root / 'execution_plan.json').read_text())
    jobs = select_jobs(manifest, plan)
    if not jobs:
        raise ValueError('Cancellation plan excludes all trials')
    if any(bool(job['config']['use_gpu']) == args.cpu for job in jobs):
        raise ValueError('CPU/GPU mode differs from the frozen trial configuration')
    validate_source(root, manifest)
    print(f'RESUME PLAN: allowed L={sorted({job["config"]["seq_len"] for job in jobs})}; '
          f'eligible={len(jobs)}; original={len(manifest["jobs"])}; '
          f'excluded L={plan["excluded_seq_lens"]}', flush=True)
    if args.dry_run:
        return
    with (root / '.scheduler.lock').open('a') as lock:
        flags = fcntl.LOCK_EX | (0 if args.wait_for_lock else fcntl.LOCK_NB)
        print('Acquiring scheduler lock; running trial workers are preserved.', flush=True)
        try:
            fcntl.flock(lock, flags)
        except BlockingIOError:
            raise RuntimeError('An experiment scheduler is already running') from None
        source = root / 'source'
        spec = importlib.util.spec_from_file_location('_frozen_hilbert_scheduler',
                                                     source / 'scripts/search_hilbert_multiscale.py')
        frozen = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(frozen)
        # Honor the same dataset identity checks as the original experiment.
        for name, info in manifest['data'].items():
            if frozen.file_hash(info['path']) != info['sha256']:
                raise ValueError('Dataset changed: ' + name)
        failures = frozen.run_stage(jobs, 'train', args, source, root)
        # Preserve completed historical L=720 winners in the result tables.
        winners, incomplete = frozen.select_winners(manifest['jobs'], root)
        eligible_groups = {job['group'] for job in jobs}
        incomplete = [group for group in incomplete if group in eligible_groups]
        test_jobs = [job for job in winners if job['group'] in eligible_groups]
        failures += frozen.run_stage(test_jobs, 'test', args, source, root)
        frozen.export_results(winners, root)
        frozen.save_json(root / 'failures.json', failures)
        frozen.save_json(root / 'status.json', dict(
            completed=not failures and not incomplete, failed_jobs=len(failures),
            incomplete_groups=incomplete, training_trials=len(jobs),
            selected_winners=len(winners), original_training_trials=len(manifest['jobs']),
            excluded_seq_lens=plan['excluded_seq_lens'],
            cancelled_unstarted_trials=len(plan.get('cancelled_settings', [])),
            retained_historical_trials=len(plan.get('retained_completed_settings', []))))
        if failures or incomplete:
            raise SystemExit('Some eligible trials failed; rerun the same command to resume')
        print('Complete for the revised execution plan:', root / 'best_results.csv', flush=True)


if __name__ == '__main__':
    main()
