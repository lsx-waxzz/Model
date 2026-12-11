import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from scripts.search_hilbert_direct import BASE, candidates, plan_jobs, select_winners, command_for, artifact_dirs
from exp.exp_long_term_forecasting import Exp_Long_Term_Forecast
from utils.metrics import metric


class SweepTests(unittest.TestCase):
    def test_candidates_reproducible_and_all_datasets_per_trial(self):
        space = {key: [value] for key, value in BASE.items()}
        space['phase_energy'] = [0.7, 0.9]
        planned = candidates(space, 2, 2021)
        self.assertEqual(planned, candidates(space, 2, 2021))
        self.assertEqual(planned[0], BASE)
        args = SimpleNamespace(mode='all', long_lengths=[192, 336, 720],
                               datasets=['ETTh1', 'NN5'], pred_lens=None)
        data = {'ETTh1': {'split': [8640, 2880, 2880]}, 'NN5': {'split': [553, 80, 158]}}
        jobs = plan_jobs(args, planned, data)
        search = [j for j in jobs if j['stage'] == 'search']
        self.assertEqual([j['trial'] for j in search], [0]*8 + [1]*8)
        self.assertEqual({j['seq_len'] for j in search}, {96})
        skipped = [j for j in jobs if j['skip_reason']]
        self.assertEqual(len(skipped), 4)
        self.assertTrue(all(j['dataset'] == 'NN5' and j['seq_len'] == 720 for j in skipped))
        self.assertTrue(all(j['parameters'] == BASE for j in jobs if j['stage'] == 'long'))

    def test_selection_uses_validation_and_requires_all_candidates(self):
        rows = [dict(stage='search', dataset='ETTh1', pred_len=96, status='complete',
                     trial=0, validation_mse=0.2, test_mse=0.9),
                dict(stage='search', dataset='ETTh1', pred_len=96, status='complete',
                     trial=1, validation_mse=0.3, test_mse=0.1)]
        self.assertEqual(select_winners(rows, 2)[0]['trial'], 0)
        rows[1]['status'] = 'failed'
        self.assertEqual(select_winners(rows, 2), [])

    def test_commands_ignore_ambient_experiment_overrides(self):
        args = SimpleNamespace(epochs=50, patience=10, gpu=0, seed=2021, threads=2)
        job = dict(dataset='NN5', id='example', seq_len=96, pred_len=24, parameters=BASE,
                   stage='search', trial=0)
        artifacts = artifact_dirs(Path('/tmp/example'), job)
        with patch.dict('os.environ', {'SEQ_LEN': '720', 'AUTO_SEARCH': '1', 'MODEL': 'Other'}):
            cmd = command_for(args, job, Path('/tmp/example'), artifacts)
        self.assertEqual(cmd[cmd.index('--seq_len')+1], '96')
        self.assertEqual(cmd[cmd.index('--model')+1], 'HilbertSVDDirect')
        self.assertNotIn('--search', cmd)
        self.assertEqual(Path(cmd[cmd.index('--log_dir')+1]), artifacts['logs'] / 'train')
        self.assertEqual(Path(cmd[cmd.index('--results_dir')+1]), artifacts['test_results'] / 'metrics')

    def test_artifact_paths_separate_datasets_parameters_lengths_and_studies(self):
        job = dict(dataset='NN5', seq_len=96, pred_len=24, parameters=BASE, stage='search', trial=0)
        output = Path('/tmp/study')
        base = artifact_dirs(output, job)
        variants = [dict(job, dataset='ETTh1'), dict(job, seq_len=192), dict(job, pred_len=36),
                    dict(job, parameters={**BASE, 'phase_energy': 0.9}), dict(job, stage='long')]
        for variant in variants:
            paths = artifact_dirs(output, variant)
            for key in base:
                self.assertNotEqual(base[key], paths[key])
        self.assertNotEqual(base, artifact_dirs(Path('/tmp/other/study'), job))
        for key, path in base.items():
            self.assertIn('/' + key + '/HilbertSVDDirect/', str(path))
            self.assertIn('/NN5/search_t00_energy0.7_dm64_lr0.001_drop0.1_wd0.0/L96_H24', str(path))


class Forecast(torch.nn.Module):
    def forward(self, x, *unused):
        return x[:, -2:] * 0.8


class StreamMetricsTests(unittest.TestCase):
    def test_unequal_batches_match_array_metrics_and_write_no_predictions(self):
        # Unequal batch sizes expose accidental averaging of per-batch means.
        batches = []
        for size, offset in [(2, 1), (1, 8)]:
            x = torch.arange(size*3*2, dtype=torch.float32).reshape(size, 3, 2) + offset
            y = x + 0.4
            batches.append((x, y, torch.zeros(size, 3, 1), torch.zeros(size, 3, 1)))
        expected = metric(np.concatenate([b[0][:, -2:].numpy()*0.8 for b in batches]),
                          np.concatenate([b[1][:, -2:].numpy() for b in batches]))
        with TemporaryDirectory() as tmp:
            exp = Exp_Long_Term_Forecast.__new__(Exp_Long_Term_Forecast)
            exp.args = SimpleNamespace(metrics_only=True, use_dtw=False, pred_len=2,
                                       label_len=1, use_amp=False, features='M', inverse=False,
                                       results_dir=tmp, test_results_dir=str(Path(tmp)/'plots'))
            exp.model, exp.device = Forecast(), torch.device('cpu')
            exp._get_data = lambda flag: (SimpleNamespace(scale=False), batches)
            exp.test('stream')
            np.testing.assert_allclose(np.load(Path(tmp)/'stream/metrics.npy'), expected, rtol=1e-6)
            self.assertFalse((Path(tmp)/'stream/pred.npy').exists())
            self.assertFalse(list(Path(tmp).rglob('*.pdf')))


if __name__ == '__main__':
    unittest.main()
