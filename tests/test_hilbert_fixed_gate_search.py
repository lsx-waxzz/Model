import io
import hashlib
import csv
import json
from pathlib import Path
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from scripts.search_hilbert_direct import BASE, candidates
from scripts.search_hilbert_fixed_gate import (SPACE, command_for, main, plan_jobs,
                                               run_batches, select_winners, wait_for_processes,
                                               reuse_completed, validate_reuse, load_task_results, write_summary)


def args(**updates):
    values = dict(datasets=['ETTh1', 'ETTh2', 'NN5'], seq_lens=[96, 720],
                  pred_lens=[96, 192, 336, 720], epochs=50, patience=10,
                  gpu=0, cpu=False, seed=2021, threads=2, plot_count=8)
    values.update(updates)
    return SimpleNamespace(**values)


class SearchTests(unittest.TestCase):
    def test_resume_summary_preserves_not_yet_revisited_completed_tasks(self):
        from tempfile import TemporaryDirectory
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            jobs = [dict(id=f't{t:02d}_ETTh1_L96_H96', trial=t, dataset='ETTh1',
                         seq_len=96, pred_len=96, parameters=BASE) for t in (0, 7)]
            for job in jobs:
                directory = root / f"trial_{job['trial']:02d}/ETTh1/L96_H96"
                directory.mkdir(parents=True)
                (directory / 'status.json').write_text(json.dumps(dict(job, status='complete', validation_mse=.3)))
            # Simulate the previously truncated summary; authoritative task files survive.
            (root / 'summary.json').write_text('[]')
            rows = load_task_results(root, jobs)
            write_summary(root, rows)
            rows[jobs[0]['id']] = dict(jobs[0], status='complete', validation_mse=.2)
            write_summary(root, rows)
            saved = json.loads((root / 'summary.json').read_text())
            self.assertEqual([r['trial'] for r in saved], [0, 7])
            self.assertEqual([r['validation_mse'] for r in saved], [.2, .3])
            with (root / 'summary.csv').open() as f:
                self.assertEqual(len(list(csv.DictReader(f))), 2)
            original = (root / 'summary.csv').read_bytes()
            write_summary(root, rows, stem='summary_recovered')
            self.assertEqual((root / 'summary.csv').read_bytes(), original)

    def test_64_candidates_extend_existing_32_and_cover_three_widths(self):
        space = json.loads(SPACE.read_text())
        old = candidates(space, 32, 2021)
        expanded = candidates(space, 64, 2021)
        self.assertEqual(expanded[:32], old)
        self.assertEqual({c['d_model'] for c in expanded}, {32, 64, 128})
        self.assertEqual(len({json.dumps(c, sort_keys=True) for c in expanded}), 64)

    def test_reuse_requires_same_training_and_keeps_source_artifacts(self):
        from tempfile import TemporaryDirectory
        with TemporaryDirectory() as tmp:
            source, target, plots = (Path(tmp) / name for name in ('old', 'new', 'plots'))
            (source / 'source').mkdir(parents=True)
            code = source / 'source/run.py'
            code.write_text('# frozen training source\n')
            job = dict(id='t00_ETTh1_L96_H96', trial=0, dataset='ETTh1', seq_len=96,
                       pred_len=96, parameters=BASE, skip_reason=None)
            plan = dict(model='HilbertSVDDirectFixedGate', options=vars(args()), jobs=[job],
                        source_hashes={'run.py': hashlib.sha256(code.read_bytes()).hexdigest()}, data={})
            (source / 'plan.json').write_text(json.dumps(plan))
            directory = source / 'trial_00/ETTh1/L96_H96'
            directory.mkdir(parents=True)
            checkpoint = directory / 'checkpoint.pth'
            checkpoint.write_bytes(b'preserve checkpoint')
            status = dict(job, status='complete', validation_mse=.3, checkpoint=str(checkpoint), setting='saved')
            status_path = directory / 'status.json'
            status_path.write_text(json.dumps(status))
            old_status = status_path.read_bytes()
            imported = reuse_completed(source, target, plots, [job, dict(job, id='new_job')], plan)
            self.assertEqual(imported, [job['id']])
            reused = json.loads((target / 'trial_00/ETTh1/L96_H96/status.json').read_text())
            self.assertEqual(reused['checkpoint'], str(checkpoint))
            self.assertEqual(status_path.read_bytes(), old_status)
            self.assertEqual(checkpoint.read_bytes(), b'preserve checkpoint')
            self.assertEqual(reuse_completed(source, target, plots, [job], plan), [])
            changed = {**plan, 'options': {**plan['options'], 'epochs': 99}}
            with self.assertRaisesRegex(ValueError, 'epochs'):
                validate_reuse(source, changed)
            changed = {**plan, 'source_hashes': {'run.py': 'different'}}
            with self.assertRaisesRegex(ValueError, 'source differs'):
                validate_reuse(source, changed)

    def test_reproducible_32_candidates_baseline_and_full_grid(self):
        space = json.loads(SPACE.read_text())
        configs = candidates(space, 32, 2021)
        self.assertEqual(configs, candidates(space, 32, 2021))
        self.assertEqual(configs[0], BASE)
        self.assertEqual(len({json.dumps(c, sort_keys=True) for c in configs}), 32)
        data = {'ETTh1': {'split': [8640, 2880, 2880]}, 'ETTh2': {'split': [8640, 2880, 2880]},
                'NN5': {'split': [553, 80, 158]}}
        jobs = plan_jobs(args(), configs, data)
        self.assertEqual(len(jobs), 32 * 3 * 2 * 4)
        self.assertEqual([j['dataset'] for j in jobs[:3]], ['ETTh1', 'ETTh2', 'NN5'])
        self.assertEqual(sum(bool(j['skip_reason']) for j in jobs), 32 * 8)
        self.assertEqual(next(j['dataset'] for j in jobs if j['trial'] == 1), 'ETTh2')

    def test_source_isolation_validation_only_and_test_checkpoint_identity(self):
        job = dict(id='t01_ETTh1_L720_H192', trial=1, dataset='ETTh1', seq_len=720,
                   pred_len=192, parameters={**BASE, 'd_model': 128, 'learning_rate': .0003})
        with patch.dict('os.environ', {'MODEL': 'wrong', 'AUTO_SEARCH': '1', 'ROOT_PATH': 'wrong'}):
            train = command_for(args(), job, Path('/tmp/train'), Path('/tmp/plots'),
                                Path('/tmp/frozen'), Path('/tmp/checkpoints'))
            test = command_for(args(), job, Path('/tmp/test'), Path('/tmp/testplots'),
                               Path('/tmp/frozen'), Path('/tmp/checkpoints'), test=True)
        self.assertEqual(train[2], '/tmp/frozen/run.py')
        self.assertIn('--skip_test', train)
        self.assertNotIn('--skip_test', test)
        self.assertNotIn('--search', train)
        self.assertEqual(train[train.index('--d_model') + 1], '128')
        self.assertEqual(train[train.index('--learning_rate') + 1], '0.0003')
        self.assertEqual(test[test.index('--is_training') + 1], '0')
        for key in ('checkpoints', 'des', 'model_id', 'root_path', 'seq_len', 'pred_len',
                    'd_model', 'learning_rate', 'train_epochs', 'random_seed'):
            self.assertEqual(train[train.index('--' + key) + 1], test[test.index('--' + key) + 1])
        self.assertTrue(Path(train[train.index('--root_path') + 1]).is_absolute())

    def test_validation_winners_are_separate_by_length_and_require_all_trials(self):
        rows = []
        for length in (96, 720):
            for trial in (0, 1):
                rows.append(dict(dataset='ETTh1', seq_len=length, pred_len=96,
                                 trial=trial, status='complete', validation_mse=float(trial == (length == 96)),
                                 test_mse=float(trial != (length == 96))))
        winners, incomplete = select_winners(rows, 2)
        self.assertFalse(incomplete)
        self.assertEqual([(r['seq_len'], r['trial']) for r in winners], [(96, 0), (720, 1)])
        rows[-1]['status'] = 'failed'
        winners, incomplete = select_winners(rows, 2)
        self.assertEqual(len(winners), 1)
        self.assertEqual(incomplete[0]['seq_len'], 720)

    def test_bounded_concurrency_and_batch_barrier(self):
        jobs = [dict(trial=t, id=f'{t}_{i}') for t in range(4) for i in range(2)]
        lock = threading.Lock()
        barrier = threading.Barrier(2, timeout=5)
        completed, active, counts = [], set(), []

        def execute(job):
            with lock:
                if job['trial'] >= 2:
                    self.assertEqual(sum(t < 2 for t in completed), 4)
                active.add(job['id'])
                counts.append(len(active))
            barrier.wait()
            with lock:
                active.remove(job['id'])
                completed.append(job['trial'])
            return job

        results = []
        run_batches(jobs, 2, 2, execute, results.append, threading.Event())
        self.assertEqual(max(counts), 2)
        self.assertEqual(len(results), 8)

    def test_configs_are_interleaved_inside_each_batch(self):
        jobs = [dict(trial=t, id=f'{t}_{i}') for t in range(4) for i in range(2)]
        order = []
        def execute(job):
            order.append(job['trial'])
            return job
        run_batches(jobs, 2, 1, execute, lambda result: None, threading.Event())
        self.assertEqual(order, [0, 1, 0, 1, 2, 3, 2, 3])

    def test_wait_detects_pid_reuse_without_signalling_anything(self):
        stopped = threading.Event()
        with patch('scripts.search_hilbert_fixed_gate.process_identity', side_effect=['original', 'reused']), \
                patch.object(stopped, 'wait') as wait:
            wait_for_processes([123], stopped)
            wait.assert_not_called()

    def test_existing_run_rejected_before_data_read(self):
        from tempfile import TemporaryDirectory
        with TemporaryDirectory() as tmp:
            existing = Path(tmp) / 'logs/HilbertSVDDirectFixedGate_search/existing'
            existing.mkdir(parents=True)
            marker = existing / 'summary.json'
            marker.write_text('keep')
            with patch('scripts.search_hilbert_fixed_gate.ROOT', Path(tmp)), \
                    patch('sys.stderr', io.StringIO()), \
                    patch('scripts.search_hilbert_fixed_gate.inspect_data') as inspect:
                with self.assertRaises(SystemExit):
                    main(['--run-id', 'existing'])
                inspect.assert_not_called()
            self.assertEqual(marker.read_text(), 'keep')


if __name__ == '__main__':
    unittest.main()
