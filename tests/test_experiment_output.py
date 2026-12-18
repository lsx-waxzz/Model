"""Check that repeated runs preserve artifacts and checkpoint identities."""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from utils.experiment_output import prepare_output_dirs
from utils.experiment_setting import make_setting


class ExperimentOutputTests(unittest.TestCase):
    def test_repeated_runs_preserve_existing_artifacts(self):
        with TemporaryDirectory() as root:
            config = dict(new_output=True, phase_energy=0.7,
                          log_dir=str(Path(root) / 'logs'),
                          results_dir=str(Path(root) / 'results'),
                          test_results_dir=str(Path(root) / 'test_results'),
                          model='HilbertSVDMultiscale', model_id='Weather_96_192',
                          data_path='weather.csv', d_model=64, learning_rate=.001,
                          dropout=.1, random_seed=2021,
                          seq_len=96, pred_len=192)
            original = SimpleNamespace(**config)
            expected_setting = make_setting(original)
            runs = []
            for _ in range(2):
                args = SimpleNamespace(**config)
                prepare_output_dirs(args)
                self.assertEqual(make_setting(args), expected_setting)
                paths = [Path(getattr(args, key)) for key in
                         ('log_dir', 'results_dir', 'test_results_dir')]
                self.assertEqual(len({path.name for path in paths}), 1)
                for path in paths:
                    self.assertTrue(path.name.startswith('energy_0.7_'))
                    (path / 'existing.txt').write_text('preserved')
                runs.append(paths)
            self.assertTrue(set(runs[0]).isdisjoint(runs[1]))
            for paths in runs:
                for path in paths:
                    self.assertEqual((path / 'existing.txt').read_text(), 'preserved')

    def test_default_keeps_legacy_behavior(self):
        args = SimpleNamespace(log_dir='./logs')
        prepare_output_dirs(args)
        self.assertEqual(vars(args), {'log_dir': './logs'})


if __name__ == '__main__':
    unittest.main()
