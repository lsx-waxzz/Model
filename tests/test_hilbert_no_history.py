"""Decoder removal contracts and CPU train/test smoke checks."""
import contextlib
import io
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from models.HilbertSVDMultiscale import Model as Full
from models.HilbertSVDMultiscaleNoGate import Model as FullNoGate
from models.HilbertSVDMultiscaleNoHistory import Model as NoHistory
from models.HilbertSVDMultiscaleNoHistoryNoGate import Model as NoHistoryNoGate
from exp.exp_hilbert_no_history import Exp_Hilbert_NoHistory
from scripts import run_hilbert_no_history as runner


def config(**kwargs):
    values = dict(seq_len=12, pred_len=6, enc_in=3, d_model=8, dropout=0.,
                  phase_energy=.9, joint_chunk_size=2, use_svd=True, use_cross_scale=True)
    values.update(kwargs)
    return SimpleNamespace(**values)


class Series(Dataset):
    channel_order = ['a', 'b', 'c']

    def __init__(self):
        t = np.arange(40, dtype=np.float32)
        self.data_x = np.stack([np.sin(t / 4), np.cos(t / 7), np.sin(t / 9)], -1)

    def __len__(self):
        return len(self.data_x) - 12 - 6 + 1

    def __getitem__(self, i):
        return self.data_x[i:i+12], self.data_x[i+12:i+18]


class NoHistoryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_only_history_columns_removed_both_gates_and_gradients(self):
        for old_cls, new_cls in ((Full, NoHistory), (FullNoGate, NoHistoryNoGate)):
            with self.subTest(gate=old_cls.use_gate):
                torch.manual_seed(2021)
                old = old_cls(config())
                rng = torch.get_rng_state()
                torch.manual_seed(2021)
                new = new_cls(config())
                torch.testing.assert_close(torch.get_rng_state(), rng, atol=0, rtol=0)
                self.assertEqual(new.signal_decoder.time_embedding.in_features, 24)
                self.assertEqual(sum(p.numel() for p in old.parameters()) -
                                 sum(p.numel() for p in new.parameters()), 12 * 8)
                for key, value in old.state_dict().items():
                    if key == '_extra_state':
                        continue
                    expected = value[:, 12:] if key == 'signal_decoder.time_embedding.weight' else value
                    torch.testing.assert_close(new.state_dict()[key], expected, atol=0, rtol=0)
                series, x = torch.randn(32, 3), torch.randn(2, 12, 3)
                old.calibrate(series)
                new.calibrate(series)
                # Activate nonlinear phase predictions and message paths.
                with torch.no_grad():
                    for a, b in zip(old.shared_predictors, new.shared_predictors):
                        a.decoder.weight.normal_(std=.1)
                        b.decoder.weight.copy_(a.decoder.weight)
                old.eval(); new.eval()
                _, a = old.forecast(x, return_components=True)
                actual, b = new.forecast(x, return_components=True)
                torch.testing.assert_close(b['decoder_input'], a['decoder_input'][..., 12:])
                for key in ('learned_delta', 'future_delta', 'future_phase', 'gate'):
                    torch.testing.assert_close(a[key], b[key])
                for scale_a, scale_b in zip(a['scales'], b['scales']):
                    for key in scale_a:
                        torch.testing.assert_close(scale_a[key], scale_b[key])
                # Removing columns equals zeroing the old direct-history path.
                with torch.no_grad():
                    old.signal_decoder.time_embedding.weight[:, :12].zero_()
                torch.testing.assert_close(actual, old(x), atol=2e-6, rtol=1e-5)
                new.train()
                new(x).square().mean().backward()
                self.assertTrue(all(torch.isfinite(p.grad).all() for p in new.parameters() if p.grad is not None))
                self.assertGreater(new.shared_predictors[0].decoder.weight.grad.abs().sum().item(), 0)

    def test_checkpoint_rejects_history_model_and_roundtrips(self):
        model = NoHistory(config())
        model.calibrate(torch.randn(30, 3))
        other = NoHistory(config())
        other.load_state_dict(model.state_dict())
        x = torch.randn(2, 12, 3)
        torch.testing.assert_close(model(x), other(x))
        with self.assertRaisesRegex(ValueError, 'no-history'):
            other.set_extra_state(Full(config()).get_extra_state())

    def test_jobs_preserve_hyperparameters_and_report_correct_gate(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            baselines = []
            for model in runner.MODEL_MAP:
                c = dict(model=model, seq_len=96, pred_len=192, learning_rate=.001, d_model=64,
                         dropout=.1, phase_energy=.9, batch_size=64, random_seed=2021,
                         use_svd=True, use_cross_scale=True, train_epochs=50, patience=10)
                baselines.append(dict(job=dict(config=c, setting=model, group=model, dataset='ETTm1'),
                                      validation_mse=.2, checkpoint='parent/checkpoint.pth',
                                      test=dict(mse=.3, mae=.2, parameters=200000)))
            jobs = runner.make_jobs(baselines, root, root / 'plots')
            for baseline, job in zip(baselines, jobs):
                for key, value in baseline['job']['config'].items():
                    if key != 'model':
                        self.assertEqual(job['config'][key], value)
                self.assertTrue(job['setting'].endswith('_no_history'))
            runner.export_results(jobs, root)
            rows = runner.shared.read_json(root / 'no_history_results.json')
            self.assertEqual([row['use_gate'] for row in rows], [True, False])
            self.assertTrue(all(row['decoder_input_dim'] == 768 and not row['decoder_history'] for row in rows))

    def test_cpu_train_test_resume_with_existing_lifecycle(self):
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            root = Path(directory)
            args = config(model='HilbertSVDMultiscaleNoHistory', task_name='long_term_forecast',
                use_gpu=False, use_multi_gpu=False, gpu_type='cuda', features='M', augmentation_ratio=0,
                batch_size=8, num_workers=0, phase_init_batch_size=4, train_epochs=2, patience=4,
                learning_rate=.001, weight_decay=0., grad_clip=1., random_seed=17, lradj='cosine',
                root_path='synthetic', data_path='synthetic', resume=True, resume_save_steps=1,
                checkpoints=str(root / 'checkpoints'), log_dir=str(root / 'trials'),
                basis_cache_dir=str(root / 'basis'), test_results_dir=str(root / 'plots'),
                stream_test_plot_count=1, inverse=False)
            exp = Exp_Hilbert_NoHistory(args)
            exp._get_data = lambda flag: (Series(), DataLoader(Series(), batch_size=8))
            exp.train('trial')
            exp.test('trial', test=1)
            summary = runner.shared.read_json(root / 'trials/trial/test_summary.json')
            self.assertTrue(np.isfinite(summary['mse']))
            self.assertTrue(list((root / 'plots/trial').glob('*.pdf')))
            previous = exp.training_summary['best_validation_loss']
            resumed = Exp_Hilbert_NoHistory(args)
            resumed._get_data = exp._get_data
            resumed.train('trial')
            self.assertEqual(resumed.training_summary['best_validation_loss'], previous)


if __name__ == '__main__':
    unittest.main()
