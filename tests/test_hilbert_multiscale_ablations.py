"""CPU numerical contracts and isolated scheduling tests; no real experiment runs."""
import fcntl
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest import mock

from scripts import run_hilbert_multiscale_ablations as runner


def parent_fixture(root):
    jobs = []
    for index, model in enumerate(runner.MODELS):
        for length in (96, 720):
            group = f'ETTm1_L{length}_H720_{model}'
            for candidate in range(2):
                setting = group + f'_candidate{candidate}'
                config = dict(model=model, seq_len=length, pred_len=720,
                              use_svd=True, use_cross_scale=True, phase_energy=.9,
                              learning_rate=[.0003, .003][candidate], d_model=[32, 128][candidate],
                              dropout=[0., .1][candidate], batch_size=32, random_seed=2021,
                              train_epochs=50, patience=10, use_gpu=True,
                              test_results_dir=str(root / 'plots'))
                job = dict(setting=setting, group=group, dataset='ETTm1', config=config)
                jobs.append(job)
                if length == 720:  # Cancelled jobs intentionally incomplete.
                    continue
                winner = candidate == index  # Gate variants have different optima.
                runner.save_json(root / 'trials' / setting / 'training_summary.json',
                                 dict(completed=True, best_validation_loss=.2 if winner else .4, best_epoch=3))
                if winner:
                    checkpoint = root / 'checkpoints' / setting / 'checkpoint.pth'
                    checkpoint.parent.mkdir(parents=True)
                    checkpoint.touch()
                    runner.save_json(root / 'best' / (group + '.json'),
                                     dict(setting=setting, config=config, validation_mse=.2))
                    runner.save_json(root / 'trials' / setting / 'test_summary.json',
                                     dict(setting=setting, mse=.3, mae=.2, parameters=100))
    runner.save_json(root / 'manifest.json', dict(jobs=jobs, source_hashes={}, data={}))
    runner.save_json(root / 'execution_plan.json', dict(excluded_seq_lens=[720]))
    runner.save_json(root / 'status.json', dict(completed=True))
    (root / '.scheduler.lock').touch()


class AblationSchedulingTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.parent = self.root / 'main'
        parent_fixture(self.parent)
        self.output = self.root / 'ablations'

    def jobs(self):
        _, baselines, readiness = runner.inspect_main(self.parent)
        self.assertTrue(readiness['ready'])
        return runner.make_jobs(baselines, self.output, self.root / 'test_results')

    def test_own_variant_best_and_all_three_switches_preserve_hyperparameters(self):
        jobs = self.jobs()
        self.assertEqual(len(jobs), 6)
        manifest = runner.read_json(self.parent / 'manifest.json')
        by_setting = {job['setting']: job for job in manifest['jobs']}
        operational = {'use_svd', 'use_cross_scale', 'model_id', 'checkpoints', 'log_dir',
                       'basis_cache_dir', 'test_results_dir', 'resume'}
        for job in jobs:
            cfg = job['config']
            parent = by_setting[job['main_setting']]['config']
            self.assertEqual({k: v for k, v in cfg.items() if k not in operational},
                             {k: v for k, v in parent.items() if k not in operational})
            self.assertEqual((cfg['use_svd'], cfg['use_cross_scale']), runner.VARIANTS[job['ablation']])
            self.assertEqual(cfg['d_model'], 32 if cfg['model'] == runner.MODELS[0] else 128)
            self.assertEqual(cfg['seq_len'], 96)
            self.assertFalse(Path(cfg['checkpoints']).exists())

    def test_dry_run_lists_partial_readiness_without_creating_output(self):
        runner.save_json(self.parent / 'status.json', dict(completed=False))
        command = [sys.executable, str(Path(runner.__file__)), '--main-run-dir', str(self.parent),
                   '--run-dir', str(self.output)]
        dry = subprocess.run(command + ['--dry-run'], capture_output=True, text=True)
        self.assertEqual(dry.returncode, 0, dry.stderr)
        self.assertIn('2 GPUs x 6 slots', dry.stdout)
        self.assertFalse(self.output.exists())

    def test_missing_candidate_or_test_and_active_parent_prevent_readiness(self):
        jobs = self.jobs()
        path = self.parent / 'trials' / jobs[0]['main_setting'] / 'test_summary.json'
        value = path.read_text()
        path.unlink()
        self.assertFalse(runner.inspect_main(self.parent)[2]['ready'])
        path.write_text(value)
        with (self.parent / '.scheduler.lock').open('r') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self.assertFalse(runner.inspect_main(self.parent)[2]['ready'])
        nonwinner = jobs[0]['main_setting'].replace('candidate0', 'candidate1')
        (self.parent / 'trials' / nonwinner / 'training_summary.json').unlink()
        self.assertFalse(runner.inspect_main(self.parent)[2]['ready'])

    def test_groups_release_independently_while_parent_runs_and_resume_appends(self):
        runner.save_json(self.parent / 'status.json', dict(completed=False))
        winner = next((self.parent / 'best').glob('*.json'))
        setting = runner.read_json(winner)['setting']
        summary = self.parent / 'trials' / setting / 'test_summary.json'
        original = summary.read_text()
        summary.unlink()
        args = SimpleNamespace(main_run_dir=str(self.parent), run_dir=str(self.output),
                               test_results_dir=str(self.root / 'plots'))
        with (self.parent / '.scheduler.lock').open('r') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            manifest, baselines, state = runner.inspect_main(self.parent)
            self.assertTrue(state['main_running'])
            self.assertFalse(state['all_groups_released'])
            self.assertEqual(len(baselines), 1)
            jobs = runner.make_jobs(baselines, self.output, args.test_results_dir)
            runner.prepare_run(args, manifest, baselines, jobs)
            mh = runner.file_hash(self.parent / 'manifest.json')
            ph = runner.file_hash(self.parent / 'execution_plan.json')
            partial, finished = runner.refresh_groups(args, mh, ph)
            self.assertFalse(finished)
            self.assertEqual(len(partial), 3)
            summary.write_text(original)
            expanded, finished = runner.refresh_groups(args, mh, ph)
            self.assertTrue(finished)
            self.assertEqual(len(expanded), 6)
            self.assertEqual(expanded[:3], partial)
            self.assertEqual(runner.refresh_groups(args, mh, ph)[0], expanded)
            manifest, baselines, state = runner.inspect_main(self.parent)
            self.assertFalse(state['ready'])  # Whole-main completion is not required.
            candidates = runner.make_jobs(baselines, self.output, args.test_results_dir)
            self.assertEqual(runner.prepare_run(args, manifest, baselines, candidates), expanded)
            candidates[0]['config']['d_model'] += 1
            with self.assertRaisesRegex(ValueError, 'Previously released'):
                runner.append_released_jobs(self.output, baselines, candidates)

    def test_dynamic_queue_releases_before_existing_trial_finishes(self):
        jobs = self.jobs()
        started, new_tested = threading.Event(), threading.Event()
        output = self.output
        first, newly_released = jobs[0]['setting'], jobs[1]['setting']

        class FakeProcess:
            pid = 12345

            def __init__(self, command, **kwargs):
                self.job = runner.read_json(command[command.index('--worker') + 1])
                self.phase = command[-1]

            def wait(self):
                setting = self.job['setting']
                if setting == first and self.phase == 'train':
                    started.set()
                    if not new_tested.wait(5):
                        return 9  # A batch-at-a-time scheduler would deadlock here.
                trial = output / 'trials' / setting
                if self.phase == 'train':
                    checkpoint = output / 'checkpoints' / setting / 'checkpoint.pth'
                    checkpoint.parent.mkdir(parents=True, exist_ok=True)
                    checkpoint.touch()
                    runner.save_json(trial / 'training_summary.json',
                                     dict(completed=True, best_validation_loss=.2, best_epoch=1))
                else:
                    runner.save_json(trial / 'test_summary.json',
                                     dict(setting=setting, mse=.3, mae=.2, parameters=50))
                    if setting == newly_released:
                        new_tested.set()
                return 0

            def terminate(self):
                new_tested.set()

        def refresh():
            if started.is_set():
                return jobs, True
            return jobs[:1], False

        args = SimpleNamespace(gpus='0,1', jobs_per_gpu=1, torch_threads=1,
                               poll_interval=.01, planned_trials=6)
        with mock.patch.object(runner.subprocess, 'Popen', FakeProcess):
            failures = runner.run_jobs(jobs[:1], output, self.root, args, refresh=refresh)
        self.assertEqual(failures, [])
        self.assertTrue(new_tested.is_set())
        status = runner.read_json(output / 'status.json')
        self.assertTrue(status['completed'])
        self.assertEqual(status['tested'], 6)

    def test_wait_dry_run_never_waits_or_starts(self):
        runner.save_json(self.parent / 'status.json', dict(completed=False))
        command = [sys.executable, str(Path(runner.__file__)), '--main-run-dir', str(self.parent),
                   '--run-dir', str(self.output), '--wait-for-main', '--dry-run']
        result = subprocess.run(command, capture_output=True, text=True, timeout=10)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertNotIn('WAIT ', result.stdout)
        self.assertFalse(self.output.exists())

    def test_snapshot_reuses_only_calibration_and_rejects_changed_data_on_resume(self):
        source = self.parent / 'source' / 'models' / 'model.py'
        source.parent.mkdir(parents=True)
        source.write_text('# frozen scientific source\n')
        data = self.root / 'data.csv'
        data.write_text('x\n1\n2\n')
        cache = self.parent / 'basis_cache' / 'basis.pth'
        cache.parent.mkdir()
        cache.write_bytes(b'calibration only')
        manifest = runner.read_json(self.parent / 'manifest.json')
        manifest.update(source_hashes={'models/model.py': runner.file_hash(source)},
                        data={'ETTm1': dict(path=str(data), sha256=runner.file_hash(data))})
        runner.save_json(self.parent / 'manifest.json', manifest)
        manifest, baselines, _ = runner.inspect_main(self.parent)
        jobs = self.jobs()
        args = SimpleNamespace(run_dir=str(self.output), main_run_dir=str(self.parent))
        runner.prepare_run(args, manifest, baselines, jobs)
        self.assertEqual((self.output / 'source/models/model.py').read_text(), source.read_text())
        self.assertEqual((self.output / 'basis_cache/basis.pth').read_bytes(), cache.read_bytes())
        self.assertFalse((self.output / 'checkpoints').exists())
        runner.prepare_run(args, manifest, baselines, jobs)
        data.write_text('x\n9\n2\n')
        with self.assertRaisesRegex(ValueError, 'Dataset changed'):
            runner.prepare_run(args, manifest, baselines, jobs)

    def test_worker_order_retry_and_completed_skip(self):
        jobs = self.jobs()
        source = self.root / 'source'
        worker = source / 'scripts/search_hilbert_multiscale.py'
        worker.parent.mkdir(parents=True)
        # A fake worker writes tiny fixtures only, never imports torch or data.
        worker.write_text('''import argparse, json, os
from pathlib import Path
p=argparse.ArgumentParser()
p.add_argument('--worker'); p.add_argument('--phase'); a=p.parse_args()
j=json.loads(Path(a.worker).read_text()); c=j['config']; trial=Path(a.worker).parent
with (trial/'calls.txt').open('a') as f: f.write(a.phase+':'+os.environ['CUDA_VISIBLE_DEVICES']+'\\n')
if a.phase=='train':
    if (trial/'fail_once').exists():
        (trial/'fail_once').unlink(); raise SystemExit(7)
    ckpt=Path(c['checkpoints'])/j['setting']/'checkpoint.pth'
    ckpt.parent.mkdir(parents=True, exist_ok=True); ckpt.touch()
    (trial/'training_summary.json').write_text(json.dumps(dict(completed=True, best_validation_loss=.25, best_epoch=2, parameters=80)))
else:
    assert (trial/'training_summary.json').exists()
    (trial/'test_summary.json').write_text(json.dumps(dict(setting=j['setting'], mse=.35, mae=.22, parameters=80)))
''')
        failed_trial = self.output / 'trials' / jobs[0]['setting']
        failed_trial.mkdir(parents=True)
        (failed_trial / 'fail_once').touch()
        # One previously trained task must go directly to testing.
        previous = self.output / 'trials' / jobs[1]['setting']
        runner.save_json(previous / 'training_summary.json',
                         dict(completed=True, best_validation_loss=.25, best_epoch=2, parameters=80))
        checkpoint = self.output / 'checkpoints' / jobs[1]['setting'] / 'checkpoint.pth'
        checkpoint.parent.mkdir(parents=True)
        checkpoint.touch()
        args = SimpleNamespace(gpus='0,1', jobs_per_gpu=6, torch_threads=1)
        failures = runner.run_jobs(jobs, self.output, source, args)
        self.assertEqual(len(failures), 1)
        self.assertEqual((failed_trial / 'calls.txt').read_text().splitlines()[0].split(':')[0], 'train')
        self.assertEqual(len((failed_trial / 'calls.txt').read_text().splitlines()), 1)
        self.assertEqual((previous / 'calls.txt').read_text().split(':')[0], 'test')
        self.assertFalse(runner.read_json(self.output / 'status.json')['completed'])
        self.assertEqual(runner.run_jobs(jobs, self.output, source, args), [])
        self.assertEqual([s.split(':')[0] for s in (failed_trial / 'calls.txt').read_text().splitlines()],
                         ['train', 'train', 'test'])
        calls = {p: p.read_text() for p in self.output.glob('trials/*/calls.txt')}
        self.assertEqual(runner.run_jobs(jobs, self.output, source, args), [])
        self.assertEqual(calls, {p: p.read_text() for p in calls})
        self.assertTrue(runner.read_json(self.output / 'status.json')['completed'])
        rows = runner.read_json(self.output / 'ablation_results.json')
        self.assertEqual(len(rows), 6)
        self.assertTrue(all(row['train_completed'] and row['test_completed'] for row in rows))
        self.assertAlmostEqual(rows[0]['mse_change_vs_full'], .05)


class AblationNumericalTests(unittest.TestCase):
    def test_three_ablations_both_gate_variants_messages_and_channel_independence(self):
        import torch
        from models.HilbertSVDMultiscale import Model
        from models.HilbertSVDMultiscaleNoGate import Model as NoGate
        torch.set_num_threads(1)
        torch.manual_seed(2021)
        x = torch.randn(2, 12, 4)
        for cls in (Model, NoGate):
            for code, (svd, cross) in runner.VARIANTS.items():
                with self.subTest(model=cls.__module__, ablation=code):
                    model = cls(SimpleNamespace(seq_len=12, pred_len=6, enc_in=4, d_model=8,
                                                dropout=0., phase_energy=.9, joint_chunk_size=2,
                                                use_svd=svd, use_cross_scale=cross))
                    if svd:
                        model.calibrate(torch.randn(30, 4), batch_size=4)
                    self.assertEqual(len(model.residual_predictors), model.K if svd else 0)
                    with torch.no_grad():
                        for head in model.shared_predictors:
                            head.decoder.weight.normal_(std=.1)
                    y, parts = model.forecast(x, return_components=True)
                    acc = torch.zeros(2, 4, 6)
                    for k, item in enumerate(parts['scales']):
                        expected = acc if cross else torch.zeros_like(item['msg'])
                        torch.testing.assert_close(item['msg'], expected)
                        if svd:
                            basis = model.shared_basis[k, :, :model.selected_rank[k]]
                            torch.testing.assert_close(basis.T @ item['residual_hat'],
                                                       torch.zeros_like(item['pred']), atol=2e-6, rtol=0)
                        else:
                            self.assertIsNone(item['residual_hat'])
                            torch.testing.assert_close(item['hist'], parts['bands'][k])
                            torch.testing.assert_close(item['band_hat'], item['pred'])
                        if cross:
                            acc += torch.diff(torch.cat([item['hist'][..., -1:], item['pred']], -1), dim=-1)
                    torch.testing.assert_close(parts['learned_delta'], sum(i['band_hat'] for i in parts['scales']))
                    if cls is NoGate:
                        torch.testing.assert_close(parts['future_delta'], parts['learned_delta'], atol=0, rtol=0)
                    gradient = torch.autograd.grad(parts['scales'][-1]['pred'].sum(),
                        model.shared_predictors[0].decoder.weight, allow_unused=True, retain_graph=True)[0]
                    if cross:
                        self.assertGreater(gradient.abs().sum().item(), 0)
                    else:
                        self.assertIsNone(gradient)
                    y.square().mean().backward()
                    self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None))
                    if not svd:
                        changed = x.clone()
                        changed[:, :, 0] = torch.randn_like(changed[:, :, 0])
                        with torch.no_grad():
                            _, other = model.forecast(changed, return_components=True)
                        for a, b in zip(parts['scales'], other['scales']):
                            torch.testing.assert_close(a['pred'][:, 1:], b['pred'][:, 1:])
                            torch.testing.assert_close(a['msg'][:, 1:], b['msg'][:, 1:])


if __name__ == '__main__':
    unittest.main()
