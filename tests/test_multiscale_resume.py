"""Train/interruption/resume equivalence with dropout and Adam state."""
import contextlib
import io
from pathlib import Path
import random
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from exp.exp_hilbert_multiscale import Exp_Hilbert_Multiscale


class Series(Dataset):
    channel_order = ['a', 'b']

    def __init__(self):
        t = np.arange(48, dtype=np.float32)
        self.data_x = np.stack([np.sin(t / 4), np.cos(t / 7)], -1)

    def __len__(self):
        return len(self.data_x) - 12 - 4 + 1

    def __getitem__(self, index):
        return (self.data_x[index:index + 12], self.data_x[index + 12:index + 16],
                np.zeros((12, 1), np.float32), np.zeros((4, 1), np.float32))


class ResumeTests(unittest.TestCase):
    def experiment(self, root, interrupt=False):
        random.seed(17)
        np.random.seed(17)
        torch.manual_seed(17)
        torch.set_num_threads(1)
        args = SimpleNamespace(model='HilbertSVDMultiscale', task_name='long_term_forecast',
            seq_len=12, pred_len=4, enc_in=2, d_model=4, dropout=.2, phase_energy=.9,
            joint_chunk_size=2, use_gpu=False, use_multi_gpu=False, gpu_type='cuda',
            features='M', augmentation_ratio=0, batch_size=8, num_workers=0,
            phase_init_batch_size=4, train_epochs=2, patience=4, learning_rate=.001,
            weight_decay=0., grad_clip=1., random_seed=17, lradj='cosine',
            root_path='synthetic', data_path='synthetic', resume=True, resume_save_steps=1,
            checkpoints=str(root / 'checkpoints'), log_dir=str(root / 'logs'),
            basis_cache_dir=str(root / 'basis'))
        exp = Exp_Hilbert_Multiscale(args)
        exp._get_data = lambda flag: (Series(), DataLoader(Series(), batch_size=8))
        if interrupt:
            optimizer = exp._select_optimizer()
            original_step = optimizer.step
            calls = [0]

            def interrupted_step(*a, **kw):
                calls[0] += 1
                if calls[0] == 3:
                    raise RuntimeError('simulated process interruption')
                return original_step(*a, **kw)

            optimizer.step = interrupted_step
            exp._select_optimizer = lambda: optimizer
        return exp

    def test_mid_epoch_resume_matches_continuous_training(self):
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            root = Path(directory)
            full = self.experiment(root / 'full')
            full.train('trial')
            partial = self.experiment(root / 'resumed', interrupt=True)
            with self.assertRaisesRegex(RuntimeError, 'simulated process interruption'):
                partial.train('trial')
            last = root / 'resumed/checkpoints/trial/last.pth'
            state = torch.load(last, weights_only=False)
            self.assertEqual((state['epoch'], state['step']), (0, 2))
            resumed = self.experiment(root / 'resumed')
            resumed.train('trial')
            expected = torch.load(root / 'full/checkpoints/trial/last.pth', weights_only=False)
            actual = torch.load(last, weights_only=False)
            self.assertTrue(actual['completed'])
            self.assertEqual(actual['best_loss'], expected['best_loss'])
            for key, value in expected['model'].items():
                if torch.is_tensor(value):
                    torch.testing.assert_close(actual['model'][key], value, atol=0, rtol=0)
                else:
                    self.assertEqual(actual['model'][key], value)
            for a, b in zip(actual['history'], expected['history']):
                for key in ('train_mse', 'train_mae', 'validation_mse', 'validation_mae', 'learning_rate'):
                    self.assertEqual(a[key], b[key])
            # Recovery after training finished but before summary publication.
            (root / 'resumed/logs/trial/training_summary.json').unlink()
            recovered = self.experiment(root / 'resumed')
            recovered.train('trial')
            self.assertEqual(recovered.training_summary['best_validation_loss'], actual['best_loss'])


if __name__ == '__main__':
    unittest.main()
