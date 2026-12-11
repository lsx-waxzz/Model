"""Check lossless Solar reshaping, spectrum math, and the new model inputs."""
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np
import pandas as pd
import torch

from data_provider.data_loader import Dataset_Custom
from scripts.prepare_wind_solar import solar_to_wide
from scripts.plot_hilbert_energy import energy_statistics, SpectrumModel
from scripts.run_hilbert import DATASETS, DATASET_TARGETS, build_commands

ROOT = Path(__file__).resolve().parents[1]
MODELS = ('HilbertSVDDirect', 'HilbertSVDDirectNoGate')


class PreparationAndSpectrumTests(unittest.TestCase):
    def solar_long(self):
        return pd.DataFrame([
            (f'2006-01-01 00:{minute:02d}:00-01:00', channel * 10 + minute, f'channel_{channel}')
            for channel in (10, 2, 1) for minute in (0, 10)
        ], columns=['date', 'data', 'cols'])

    def test_reshape_preserves_values_local_clock_and_channel_order(self):
        wide = solar_to_wide(self.solar_long())
        self.assertEqual(list(wide), ['date', 'channel_1', 'channel_2', 'channel_10'])
        self.assertEqual(str(wide.date.iloc[0]), '2006-01-01 00:00:00')
        np.testing.assert_array_equal(wide.iloc[:, 1:], [[10, 20, 100], [20, 30, 110]])

    def test_reshape_rejects_duplicate_and_missing_measurements(self):
        raw = self.solar_long()
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            solar_to_wide(pd.concat([raw, raw.iloc[:1]]))
        with self.assertRaisesRegex(ValueError, 'Missing'):
            solar_to_wide(raw.iloc[1:])

    def test_energy_uses_squared_singular_values_and_minimum_rank(self):
        stats = energy_statistics([1, .5, 3])
        np.testing.assert_allclose(stats['energy_fraction'], np.array([9, 1, .25]) / 10.25)
        self.assertEqual(stats['rank90'], 2)
        self.assertEqual(stats['cumulative_energy'][-1], 1.)
        self.assertIsNone(energy_statistics([0, 0])['rank90'])
        self.assertEqual(energy_statistics([5])['rank90'], 1)

    def test_streamed_spectrum_matches_explicit_centered_svd(self):
        torch.set_num_threads(2)
        torch.manual_seed(2021)
        cfg = SimpleNamespace(seq_len=16, pred_len=8, enc_in=4, d_model=8, dropout=0., phase_energy=.9)
        model = SpectrumModel(cfg)
        histories = torch.randn(9, 16, 4)
        # The model's calibration phase matrix is channel x (windows * time).
        delta = model._phase_features(histories)[2]
        matrix = delta.permute(1, 0, 2).reshape(4, -1).double()
        matrix -= matrix.mean(dim=1, keepdim=True)
        expected = torch.linalg.svdvals(matrix).numpy()
        model.initialize_basis_from_batches([histories[:4], histories[4:]])
        np.testing.assert_allclose(model.full_precision_spectrum, expected, rtol=1e-7, atol=1e-7)


class WindSolarIntegrationTests(unittest.TestCase):
    def test_launcher_defaults(self):
        for name in ('Wind', 'Solar'):
            options = [dict(zip(c[3::2], c[4::2])) for c in build_commands(name, env={})]
            self.assertEqual([int(o['--pred_len']) for o in options], [96, 192, 336, 720])
            for o in options:
                self.assertEqual(o['--target'], DATASET_TARGETS[name])
                self.assertEqual(o['--seq_len'], '96')
                self.assertEqual(int(o['--enc_in']), DATASETS[name][3])
                self.assertFalse(any(k.startswith('--search') for k in o))

    def test_local_data_splits_and_direct_models_at_longest_horizon(self):
        torch.set_num_threads(2)
        for name in ('Wind', 'Solar'):
            folder, filename, _, channels, frequency, length, _ = DATASETS[name]
            if not (ROOT / 'dataset' / folder / filename).exists():
                self.skipTest(name + ' local data unavailable')
            cfg = SimpleNamespace(seq_len=length, pred_len=720, enc_in=channels,
                                  d_model=64, dropout=.1, phase_energy=.9, augmentation_ratio=0)
            splits = [Dataset_Custom(cfg, str(ROOT / 'dataset' / folder), flag=flag,
                                     size=[length, length // 2, 720], features='M', data_path=filename,
                                     target=DATASET_TARGETS[name], timeenc=1, freq=frequency)
                      for flag in ('train', 'val', 'test')]
            for split in splits:
                self.assertGreater(len(split), 0)
                np.testing.assert_allclose(split.scaler.mean_, splits[0].scaler.mean_)
                for i in (0, len(split) - 1):
                    x, y, xm, ym = split[i]
                    self.assertEqual(x.shape, (96, channels))
                    self.assertEqual(y.shape, (768, channels))
                    self.assertTrue(all(np.isfinite(v).all() for v in (x, y, xm, ym)))
            train = splits[0]
            # This is an integration smoke check, not the full plotting calibration.
            history = torch.tensor(np.stack([train[i][0] for i in np.linspace(0, len(train)-1, 8, dtype=int)]), dtype=torch.float32)
            for name_model in MODELS:
                with self.subTest(dataset=name, model=name_model):
                    model = import_module('models.' + name_model).Model(cfg)
                    model.initialize_basis_from_batches([history])
                    for i, split in enumerate(splits):
                        model.train(i == 0)
                        x = torch.tensor(split[0][0][None], dtype=torch.float32)
                        with torch.set_grad_enabled(i == 0):
                            prediction = model(x)
                            self.assertEqual(tuple(prediction.shape), (1, 720, channels))
                            self.assertTrue(torch.isfinite(prediction).all())
                            if i == 0:
                                target = torch.tensor(split[0][1][-720:][None], dtype=torch.float32)
                                (prediction-target).square().mean().backward()
                                self.assertTrue(all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters()))


if __name__ == '__main__':
    unittest.main()
