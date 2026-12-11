"""Meaningful gradient, calibration, persistence, and experiment-plan checks."""
import io
from types import SimpleNamespace
import unittest
import threading

import torch

from models.HilbertSVDDirectLearnable import Model
from scripts.run_hilbert_learnable import NAMES, plan_jobs, command_for, run_jobs
from pathlib import Path


def config(**updates):
    values = dict(seq_len=96, pred_len=24, enc_in=7, d_model=8,
                  dropout=0.0, phase_energy=0.7)
    values.update(updates)
    return SimpleNamespace(**values)


class LearnableSelectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_forecast_loss_updates_both_parameters_including_one_channel(self):
        for channels in (1, 7):
            with self.subTest(channels=channels):
                torch.manual_seed(2021)
                model = Model(config(enc_in=channels))
                histories = torch.randn(5, 96, channels)
                model.initialize_basis(histories)
                optimizer = torch.optim.Adam(model.parameters(), lr=.001)
                before = [p.detach().clone() for p in (model.energy_logit, model.rank_logit)]
                loss = (model(histories) - torch.randn(5, 24, channels)).square().mean()
                loss.backward()
                for parameter in (model.energy_logit, model.rank_logit):
                    self.assertIsNotNone(parameter.grad)
                    self.assertTrue(torch.isfinite(parameter.grad))
                    self.assertGreater(abs(parameter.grad.item()), 1e-10)
                optimizer.step()
                for old, new in zip(before, (model.energy_logit, model.rank_logit)):
                    self.assertFalse(torch.equal(old, new))

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA is required for device regression')
    def test_cuda_calibration_then_backward(self):
        # Reproduce the actual pipeline: model on CUDA, float64 SVD on CPU.
        for channels, streaming in ((7, False), (7, True), (321, True), (1, True)):
            with self.subTest(channels=channels, streaming=streaming):
                torch.manual_seed(2021)
                model = Model(config(enc_in=channels, pred_len=96, d_model=64)).cuda()
                histories = torch.randn(6, 96, channels)
                if streaming:
                    model.initialize_basis_from_batches(histories.split(2))
                else:
                    model.initialize_basis(histories.cuda())
                self.assertEqual(model.shared_basis.device.type, 'cuda')
                self.assertEqual(int(model.basis_window_count), len(histories))
                self.assertGreater(model.rank, 0)
                model.eval()
                x = histories[:2].cuda()
                prediction = model(x)
                self.assertTrue(torch.isfinite(prediction).all())
                optimizer = torch.optim.Adam(model.parameters(), lr=.001)
                before = [p.detach().clone() for p in (model.energy_logit, model.rank_logit)]
                (prediction - torch.randn_like(prediction)).square().mean().backward()
                for parameter in (model.energy_logit, model.rank_logit):
                    self.assertTrue(torch.isfinite(parameter.grad))
                    self.assertGreater(abs(parameter.grad.item()), 1e-10)
                optimizer.step()
                for old, new in zip(before, (model.energy_logit, model.rank_logit)):
                    self.assertFalse(torch.equal(old, new))
                self.assertTrue(0 < model.selection_statistics()['energy_threshold'] < 1)
                restored = Model(config(enc_in=channels, pred_len=96, d_model=64)).cuda()
                restored.load_state_dict(model.state_dict())
                restored.eval()
                with torch.no_grad():
                    torch.testing.assert_close(restored(x), model(x))

    def test_full_basis_and_soft_decomposition(self):
        torch.manual_seed(7)
        model = Model(config(phase_energy=.1))
        model.initialize_basis(torch.randn(8, 96, 7))
        self.assertLess(model.rank, 7)
        torch.testing.assert_close(model.shared_basis.T @ model.shared_basis, torch.eye(7))
        delta = torch.randn(2, 7, 95)
        coefficients, residual = model.decompose(delta)
        torch.testing.assert_close(model.weighted_basis() @ coefficients + residual, delta)
        before = model.mode_weights().detach().clone()
        with torch.no_grad():
            model.energy_logit.add_(2)
            model.rank_logit.add_(2)
        self.assertTrue((model.mode_weights() >= before).all())
        self.assertGreater(model.mode_weights().sum(), before.sum())

    def test_checkpoint_and_batched_calibration(self):
        torch.manual_seed(13)
        histories = torch.randn(8, 96, 7)
        model = Model(config())
        model.initialize_basis_from_batches(histories.split(3))
        self.assertEqual(int(model.basis_window_count), 8)
        state = {k: v.clone() for k,v in model.state_dict().items()}
        model.initialize_basis(histories * 2)
        for key,value in state.items():
            torch.testing.assert_close(model.state_dict()[key], value)
        buffer = io.BytesIO()
        torch.save(model.state_dict(), buffer)
        buffer.seek(0)
        restored = Model(config())
        restored.load_state_dict(torch.load(buffer, weights_only=True))
        model.eval()
        restored.eval()
        torch.testing.assert_close(model(histories), restored(histories))
        self.assertEqual(model.selection_statistics(), restored.selection_statistics())

    def test_all_requested_lengths_and_constant_input(self):
        for length in (96, 720):
            for horizon in (96, 192, 336, 720):
                model = Model(config(seq_len=length, pred_len=horizon))
                x = torch.randn(2, length, 7)
                model.initialize_basis(x)
                prediction = model(x)
                self.assertEqual(prediction.shape, (2, horizon, 7))
                self.assertTrue(torch.isfinite(prediction).all())
                constant = torch.ones_like(x) * 3
                torch.testing.assert_close(model(constant), torch.full((2, horizon, 7), 3.))
        model = Model(config(enc_in=1))
        model.initialize_basis(torch.ones(2, 96, 1))
        self.assertTrue(torch.isfinite(model(torch.ones(2, 96, 1))).all())

    def test_uncalibrated_and_invalid_configuration(self):
        with self.assertRaises(RuntimeError):
            Model(config())(torch.randn(2, 96, 7))
        for updates in (dict(phase_energy=1), dict(phase_energy=0),
                        dict(phase_rank_init=8), dict(phase_energy_temperature=0)):
            with self.assertRaises(ValueError):
                Model(config(**updates))

    def test_same_dataset_jobs_use_all_parallel_slots(self):
        barrier = threading.Barrier(2)
        lock = threading.Lock()
        state = dict(active=0, peak=0)
        completed = []
        def execute(job):
            with lock:
                state['active'] += 1
                state['peak'] = max(state['peak'], state['active'])
            barrier.wait(timeout=5)
            with lock:
                state['active'] -= 1
            return job['id']
        run_jobs([dict(dataset='ECL', id=i) for i in range(4)], 2, execute, completed.append)
        self.assertEqual(sorted(completed), [0, 1, 2, 3])
        self.assertEqual(state['peak'], 2)

    def test_plan_has_96_combinations_and_preserves_short_dataset_lengths(self):
        args = SimpleNamespace(datasets=NAMES, seq_lens=[96,720], pred_lens=None,
                               epochs=50, patience=10, gpu=0, cpu=False,
                               seed=2021, threads=2, plot_count=8)
        data={name: dict(split=[8640,2880,2880]) for name in NAMES}
        data['ILI']['split']=[676,97,193]
        data['NN5']['split']=[553,80,158]
        jobs=plan_jobs(args,data)
        self.assertEqual(len(jobs),96)
        self.assertEqual(sum(not job['skip_reason'] for job in jobs),88)
        for name in ('ILI','NN5'):
            subset=[job for job in jobs if job['dataset']==name]
            self.assertEqual({j['pred_len'] for j in subset},{24,36,48,60})
            self.assertTrue(all(j['skip_reason'] for j in subset if j['seq_len']==720))
        command=command_for(args,jobs[0],Path('/tmp/test_logs'),Path('/tmp/test_plots'))
        self.assertEqual(command[command.index('--model')+1],'HilbertSVDDirectLearnable')
        self.assertIn('--metrics_only',command)
        self.assertEqual(command[command.index('--test_results_dir')+1],'/tmp/test_plots')


if __name__=='__main__':
    unittest.main()
