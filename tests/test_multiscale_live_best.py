import fcntl
import json
from pathlib import Path
import tempfile
import subprocess
import sys
import time
import hashlib
import unittest

from scripts.live_hilbert_multiscale_best import Reporter, LiveTester, launch_root, save_json, scheduler_running
from scripts.resume_hilbert_multiscale import select_jobs


class LiveBestTests(unittest.TestCase):
    def test_cancellation_filters_lookback_and_preserves_active_jobs(self):
        jobs = [dict(setting='long', config=dict(seq_len=720, pred_len=96)),
                dict(setting='future720', config=dict(seq_len=96, pred_len=720)),
                dict(setting='short', config=dict(seq_len=36, pred_len=60)),
                dict(setting='active', config=dict(seq_len=96, pred_len=96))]
        plan = dict(excluded_seq_lens=[720], inherited_workers=[{'setting': 'active'}])
        self.assertEqual([job['setting'] for job in select_jobs(dict(jobs=jobs), plan)],
                         ['active', 'future720', 'short'])
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            save_json(root / 'execution_plan.json', plan)
            tester = LiveTester(root)
            tester.tick([jobs[0]])
            self.assertFalse(tester.pending)
            self.assertFalse(tester.active)

    def test_group_completion_selection_and_later_test_results(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            jobs = []
            for model in ('HilbertSVDMultiscale', 'HilbertSVDMultiscaleNoGate'):
                for d in (32, 64):
                    jobs.append(dict(group='ETTh1_L96_H96_' + model, dataset='ETTh1',
                        setting=f'{model}_d{d}', config=dict(model=model, seq_len=96, pred_len=96,
                        learning_rate=.001, d_model=d, dropout=.1, phase_energy=.9)))
            save_json(root / 'manifest.json', dict(jobs=jobs))
            reporter = Reporter(root)

            def finish(index, loss):
                job = jobs[index]
                checkpoint = root / 'checkpoints' / job['setting'] / 'checkpoint.pth'
                checkpoint.parent.mkdir(parents=True)
                checkpoint.touch()
                save_json(root / 'trials' / job['setting'] / 'training_summary.json', dict(
                    completed=True, best_validation_loss=loss, best_epoch=3,
                    checkpoint=str(checkpoint), parameters=100))

            finish(0, .4)
            self.assertEqual(reporter.refresh(), 0)
            self.assertFalse((root / 'best').exists())
            finish(1, .3)
            self.assertEqual(reporter.refresh(), 1)
            selected = json.loads((root / 'best' / (jobs[0]['group'] + '.json')).read_text())
            self.assertEqual(selected['setting'], jobs[1]['setting'])
            row = json.loads((root / 'best_results.json').read_text())[0]
            self.assertFalse(row['test_completed'])
            self.assertIsNone(row['test_mse'])
            self.assertEqual(json.loads((root / 'best_models_by_validation.json').read_text()), {})
            finish(2, .2)
            finish(3, .25)
            self.assertEqual(reporter.refresh(), 2)
            across = json.loads((root / 'best_models_by_validation.json').read_text())
            self.assertEqual(across['ETTh1_L96_H96']['model'], 'HilbertSVDMultiscaleNoGate')
            result = dict(mse=.9, mae=.7, inference_ms_per_sample=.2, gpu_peak_allocated_mib=None,
                          gpu_peak_reserved_mib=None, gpu_peak_allocated_pct=None, gpu_device_used_peak_pct=None)
            save_json(root / 'trials' / jobs[2]['setting'] / 'test_summary.json', result)
            reporter.refresh()
            rows = json.loads((root / 'best_results.json').read_text())
            self.assertTrue(rows[1]['test_completed'])
            self.assertEqual(rows[1]['test_mse'], .9)
            # An adverse test score must not change validation-selected winners.
            across = json.loads((root / 'best_models_by_validation.json').read_text())
            self.assertEqual(across['ETTh1_L96_H96']['model'], 'HilbertSVDMultiscaleNoGate')
            status = json.loads((root / 'live_best_status.json').read_text())
            self.assertEqual(status['completed_training_trials'], 4)
            self.assertEqual(status['tested_winners'], 1)

    def test_scheduler_lock_and_launch_override(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.assertFalse(scheduler_running(root))
            with (root / '.scheduler.lock').open('a') as stream:
                fcntl.flock(stream, fcntl.LOCK_EX)
                self.assertTrue(scheduler_running(root))
            self.assertFalse(scheduler_running(root))
            self.assertEqual(launch_root(['python', 'search.py', '--run-dir', '/tmp/a',
                                          '--run-dir=/tmp/b']), Path('/tmp/b'))

    def test_launch_wrapper_publishes_before_exit_and_preserves_exit_code(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            job = dict(group='group', dataset='ETTh1', setting='trial', config=dict(
                model='HilbertSVDMultiscale', seq_len=96, pred_len=96, learning_rate=.001,
                d_model=32, dropout=.1, phase_energy=.9))
            save_json(root / 'manifest.json', dict(jobs=[job]))
            script = Path(__file__).resolve().parents[1] / 'scripts/live_hilbert_multiscale_best.py'
            code = '''
import json, pathlib, sys, time
root = pathlib.Path(sys.argv[-1])
checkpoint = root / 'checkpoints/trial/checkpoint.pth'
checkpoint.parent.mkdir(parents=True)
checkpoint.touch()
summary = root / 'trials/trial/training_summary.json'
summary.parent.mkdir(parents=True)
temporary = summary.with_suffix('.tmp')
temporary.write_text(json.dumps(dict(completed=True, best_validation_loss=.3,
    best_epoch=1, checkpoint=str(checkpoint), parameters=100)))
temporary.replace(summary)
time.sleep(.15)
sys.exit(7)
'''
            result = subprocess.run([sys.executable, str(script), '--interval', '.02', '--report-only', '--launch',
                                     sys.executable, '-c', code, '--run-dir', str(root)],
                                    capture_output=True, text=True, timeout=15)
            self.assertEqual(result.returncode, 7, result.stderr)
            self.assertTrue((root / 'best/group.json').exists())
            self.assertTrue((root / 'best_results.csv').exists())

    def test_live_test_queue_is_bounded_and_skips_completed_tests(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / 'source/scripts/search_hilbert_multiscale.py'
            source.parent.mkdir(parents=True)
            source.write_text('''
import json, pathlib, sys, time
assert sys.argv[-2:] == ['--phase', 'test']
spec = pathlib.Path(sys.argv[sys.argv.index('--worker') + 1])
time.sleep(.08)
with (spec.parent / 'invocations.txt').open('a') as stream:
    stream.write('test\\n')
temporary = spec.parent / 'test_summary.json.tmp'
temporary.write_text(json.dumps({'mse': .1}))
temporary.replace(spec.parent / 'test_summary.json')
''')
            save_json(root / 'manifest.json', dict(source_hashes={
                'scripts/search_hilbert_multiscale.py': hashlib.sha256(source.read_bytes()).hexdigest()}))
            jobs = [dict(setting=f'trial_{i}', config={'use_gpu': False}) for i in range(3)]
            for job in jobs:
                (root / 'trials' / job['setting']).mkdir(parents=True)
            tester = LiveTester(root, workers=1)
            try:
                for _ in range(300):
                    tester.tick(jobs)
                    self.assertLessEqual(len(tester.active), 1)
                    if not tester.active and not tester.pending:
                        break
                    time.sleep(.01)
                else:
                    self.fail('Live queue did not drain')
                tester.tick(jobs)
                self.assertFalse(tester.active)
                for job in jobs:
                    self.assertEqual((root / 'trials' / job['setting'] / 'invocations.txt').read_text(), 'test\n')
                queue = json.loads((root / 'live_test_queue.json').read_text())
                self.assertEqual(queue['completed'], 3)
                self.assertEqual(queue['failed'], [])
            finally:
                tester.close()

    def test_failed_live_test_has_bounded_persistent_retries(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / 'source/scripts/search_hilbert_multiscale.py'
            source.parent.mkdir(parents=True)
            source.write_text('raise SystemExit(2)\n')
            save_json(root / 'manifest.json', dict(source_hashes={
                'scripts/search_hilbert_multiscale.py': hashlib.sha256(source.read_bytes()).hexdigest()}))
            job = dict(setting='failure', config={'use_gpu': False})
            (root / 'trials/failure').mkdir(parents=True)
            tester = LiveTester(root, max_attempts=2)
            try:
                for attempt in range(2):
                    if job['setting'] in tester.attempts:
                        tester.attempts[job['setting']]['retry_after'] = 0
                    tester.tick([job])
                    for _ in range(100):
                        time.sleep(.01)
                        tester.tick([job], allow_start=False)
                        if not tester.active:
                            break
                    self.assertFalse(tester.active)
                tester.tick([job])
                self.assertEqual(tester.attempts['failure']['attempts'], 2)
                self.assertFalse(tester.active)
                queue = json.loads((root / 'live_test_queue.json').read_text())
                self.assertEqual(queue['failed'], ['failure'])
                restarted = LiveTester(root, max_attempts=2)
                restarted.tick([job])
                self.assertFalse(restarted.active)
            finally:
                tester.close()


if __name__ == '__main__':
    unittest.main()
