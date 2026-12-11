"""Integration checks using the three local CSVs when they are available."""
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np
import pandas as pd
import torch

from data_provider.data_loader import Dataset_Custom
from scripts.run_hilbert import build_commands


ROOT = Path(__file__).resolve().parents[1]
PRESETS = {
    'NN5': ('nn5.csv', 111, 'd', 'T111', [24, 36, 48, 60]),
    'US_Birth': ('us_births.csv', 1, 'd', 'channel_1', [96, 192, 336, 720]),
    'ZafNoo': ('ZafNoo.csv', 11, '30min', 'ZAF_NOO_E3_IRR_Mdo_Jt_2', [96, 192, 336, 720]),
}
INPUT_LENGTHS = {'NN5': 36, 'US_Birth': 96, 'ZafNoo': 96}
LOCAL_DATA = all((ROOT / 'dataset' / name / spec[0]).is_file() for name, spec in PRESETS.items())


class NewDatasetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def datasets(self, name, horizon):
        filename, _, frequency, target, _ = PRESETS[name]
        seq_len = INPUT_LENGTHS[name]
        return [Dataset_Custom(
            SimpleNamespace(augmentation_ratio=0), str(ROOT / 'dataset' / name),
            flag=split, size=[seq_len, seq_len // 2, horizon], features='M', data_path=filename,
            target=target, timeenc=1, freq=frequency,
        ) for split in ('train', 'val', 'test')]

    def test_launcher_presets_have_explicit_targets_and_exact_horizons(self):
        for name, (filename, channels, frequency, target, horizons) in PRESETS.items():
            commands = build_commands(name, env={})
            options = [dict(zip(command[3::2], command[4::2])) for command in commands]
            self.assertEqual([int(o['--pred_len']) for o in options], horizons)
            for option in options:
                self.assertEqual(option['--target'], target)
                self.assertEqual(option['--data'], 'custom')
                self.assertEqual(option['--data_path'], filename)
                self.assertEqual(option['--freq'], frequency)
                self.assertEqual(option['--enc_in'], str(channels))
                self.assertEqual(option['--seq_len'], str(INPUT_LENGTHS[name]))
                self.assertEqual(option['--label_len'], str(INPUT_LENGTHS[name] // 2))
                self.assertEqual(option['--is_training'], '1')
                self.assertFalse(any(key.startswith('--search') for key in option))

    @unittest.skipUnless(LOCAL_DATA, 'New dataset CSVs are not installed')
    def test_data_quality_split_lengths_and_training_only_scaling(self):
        for name, (filename, channels, frequency, target, horizons) in PRESETS.items():
            seq_len = INPUT_LENGTHS[name]
            raw = pd.read_csv(ROOT / 'dataset' / name / filename)
            dates = pd.to_datetime(raw.date)
            self.assertTrue(dates.is_monotonic_increasing and dates.is_unique)
            expected_step = pd.Timedelta(days=1) if frequency == 'd' else pd.Timedelta(minutes=30)
            self.assertTrue((dates.diff().iloc[1:] == expected_step).all())
            self.assertEqual(len(raw.columns) - 1, channels)
            self.assertTrue(np.isfinite(raw.drop(columns='date').to_numpy()).all())
            order = [c for c in raw.columns if c not in ('date', target)] + [target]
            n_train, n_test = int(len(raw) * .7), int(len(raw) * .2)
            n_val = len(raw) - n_train - n_test
            expected_mean = raw[order].iloc[:n_train].mean().to_numpy()
            for horizon in horizons:
                with self.subTest(dataset=name, horizon=horizon):
                    splits = self.datasets(name, horizon)
                    self.assertEqual([len(d) for d in splits],
                                     [n_train - seq_len - horizon + 1, n_val - horizon + 1, n_test - horizon + 1])
                    for split in splits:
                        self.assertGreater(len(split), 0)
                        np.testing.assert_allclose(split.scaler.mean_, expected_mean)
                        for index in (0, len(split) - 1):
                            x, y, x_mark, y_mark = split[index]
                            self.assertEqual(x.shape, (seq_len, channels))
                            self.assertEqual(y.shape, (seq_len // 2 + horizon, channels))
                            self.assertTrue(all(np.isfinite(v).all() for v in (x, y, x_mark, y_mark)))

    @unittest.skipUnless(LOCAL_DATA, 'New dataset CSVs are not installed')
    def test_all_models_calibrate_and_predict_every_requested_horizon(self):
        for name, (_, channels, _, _, horizons) in PRESETS.items():
            for horizon in horizons:
                splits = self.datasets(name, horizon)
                train = splits[0]
                for model_name in ('HilbertSVDDirect', 'HilbertSVDDirectNoGate'):
                    with self.subTest(dataset=name, horizon=horizon, model=model_name):
                        torch.manual_seed(2021)
                        cfg = SimpleNamespace(seq_len=INPUT_LENGTHS[name], pred_len=horizon, enc_in=channels,
                                              d_model=64, dropout=.1, phase_energy=.9)
                        model = import_module('models.' + model_name).Model(cfg)

                        def histories():
                            for start in range(0, len(train), 64):
                                yield torch.as_tensor(np.stack([
                                    train[i][0] for i in range(start, min(start + 64, len(train)))
                                ]), dtype=torch.float32)

                        model.initialize_basis_from_batches(histories())
                        self.assertEqual(model.basis_window_count.item(), len(train))
                        for index, split in enumerate(splits):
                            model.train(index == 0)
                            x = torch.as_tensor(np.stack([split[0][0], split[len(split) - 1][0]]), dtype=torch.float32)
                            with torch.set_grad_enabled(index == 0):
                                output = model(x)
                                self.assertEqual(tuple(output.shape), (2, horizon, channels))
                                self.assertTrue(torch.isfinite(output).all())
                                if index == 0:
                                    target = torch.as_tensor(np.stack([
                                        split[0][1][-horizon:], split[len(split) - 1][1][-horizon:]
                                    ]), dtype=torch.float32)
                                    (output - target).square().mean().backward()
                                    self.assertTrue(all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters()))


if __name__ == '__main__':
    unittest.main()
