import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from exp.exp_long_term_forecasting import Exp_Long_Term_Forecast
from scripts.run_hilbert import DATASETS, build_commands
from utils.experiment_setting import config_digest
from utils.hilbert_search import plan_trials, run_search, search_space, replay_command


class SearchTests(unittest.TestCase):
    def test_plans_are_unique_deterministic_and_keep_initial(self):
        args = SimpleNamespace(random_seed=2021, search_trials=8, d_model=64, dropout=0.1)
        space = {'d_model': [32, 64], 'dropout': [0.0, 0.1]}
        plans = plan_trials(args, space)
        self.assertEqual(plans, plan_trials(args, space))
        self.assertEqual(len(plans), 4)
        self.assertEqual(plans[0], {'d_model': 64, 'dropout': 0.1})

    def test_launcher_has_all_presets_and_overrides(self):
        self.assertEqual(len(DATASETS), 14)
        for dataset in DATASETS:
            commands = build_commands(dataset, env={})
            self.assertEqual(len(commands), 4)
            self.assertIn('HilbertSVDDirect', commands[0])
        command = build_commands('ETTh1', [720], search=True, test=True,
                                 overrides=['--train_epochs', '2'], env={})[0]
        self.assertIn('--search', command)
        self.assertEqual(command[command.index('--is_training') + 1], '0')
        self.assertEqual(command[-2:], ['--train_epochs', '2'])
        direct = build_commands('ETTh1', [336], env={})[0]
        searched = build_commands('ETTh1', [336], search=True, env={})[0]
        self.assertEqual(direct[direct.index('--seq_len') + 1], '96')
        self.assertEqual(searched[searched.index('--seq_len') + 1], '96')

    def test_base_model_search_has_no_manual_component_initialization(self):
        args = SimpleNamespace(model='HilbertSVDDirect', search_space=None, seq_len=96)
        space = search_space(args)
        self.assertNotIn('phase_shared_weight', space)
        self.assertNotIn('phase_strength', space)
        self.assertNotIn('hilbert_depth', space)

    def test_replay_omits_empty_extra_tag_for_windows(self):
        class ReplayArgs(SimpleNamespace):
            def __getattr__(self, key):
                return 0
        args = ReplayArgs(hilbert_scales=[1, 4, 16], extra_tag='', distil=True)
        command = replay_command(args, False)
        self.assertNotIn('--extra_tag', command)
        self.assertNotIn('', command)

    def test_validation_weights_elements_not_batches(self):
        class ZeroModel(torch.nn.Module):
            def forward(self, x, *unused):
                return x * 0
        experiment = Exp_Long_Term_Forecast.__new__(Exp_Long_Term_Forecast)
        experiment.args = SimpleNamespace(label_len=0, pred_len=1, features='M', use_amp=False)
        experiment.model = ZeroModel()
        experiment.device = torch.device('cpu')
        loader = [(torch.zeros(2, 1, 1), torch.ones(2, 1, 1), torch.zeros(2, 1, 1), torch.zeros(2, 1, 1)),
                  (torch.zeros(1, 1, 1), torch.full((1, 1, 1), 3.0), torch.zeros(1, 1, 1), torch.zeros(1, 1, 1))]
        self.assertAlmostEqual(experiment.vali(None, loader, torch.nn.MSELoss()), 11 / 3)

    def test_search_only_tests_validation_winner_and_resumes(self):
        workspace = Path(__file__).resolve().parents[1]
        temporary_root = workspace / 'results'
        temporary_root.mkdir(exist_ok=True)
        with TemporaryDirectory(dir=temporary_root) as temporary:
            root = Path(temporary)
            (root / 'models').mkdir()
            (root / 'models/HilbertSVDDirect.py').write_text('# fixture', encoding='utf-8')
            space_path = root / 'space.json'
            space_path.write_text(json.dumps({'d_model': [16, 32]}), encoding='utf-8')
            args = SimpleNamespace(model='HilbertSVDDirect', model_id='test', seq_len=48, label_len=24,
                                   pred_len=96, random_seed=2021, d_model=16, des='test',
                                   hilbert_scales=[1, 4, 16], search_trials=2, search_space=str(space_path),
                                   search_dir=str(root / 'search'), checkpoints=str(root / 'checkpoints'),
                                   search_no_resume=False, search_dry_run=False, search=True,
                                   is_training=1, skip_test=False, itr=1, data_path='fixture.csv')
            calls = []
            class FakeExperiment:
                def __init__(self, config):
                    self.args = config
                def train(self, setting):
                    calls.append(('train', self.args.d_model))
                    path = Path(self.args.checkpoints) / setting
                    path.mkdir(parents=True, exist_ok=True)
                    (path / 'checkpoint.pth').write_bytes(b'fixture')
                    self.training_summary = dict(best_validation_loss=1 / self.args.d_model,
                                                 best_epoch=2, epochs_completed=3)
                def test(self, setting, test=0):
                    calls.append(('test', self.args.d_model))
                    path = root / 'results' / setting
                    path.mkdir(parents=True, exist_ok=True)
                    np.save(path / 'metrics.npy', np.array([0.4, 0.5, 0.7, 1.0, 2.0]))
            with patch('utils.hilbert_search.ROOT', root), \
                 patch('utils.hilbert_search.study_fingerprint', return_value='fixture'), \
                 patch('utils.hilbert_search.write_replay_scripts'):
                result = run_search(args, FakeExperiment)
                self.assertEqual(result['parameters']['d_model'], 32)
                self.assertEqual(calls, [('train', 16), ('train', 32), ('test', 32)])
                calls.clear()
                run_search(args, FakeExperiment)
                self.assertEqual(calls, [('test', 32)])
                args.is_training = 0
                calls.clear()
                run_search(args, FakeExperiment)
                self.assertEqual(calls, [('test', 32)])

    def test_test_mode_uses_same_config_hash(self):
        args = SimpleNamespace(model='HilbertSVDDirect', d_model=64, is_training=1, search=True,
                               checkpoints='a', device='cpu')
        digest = config_digest(args)
        args.is_training, args.checkpoints = 0, 'b'
        self.assertEqual(config_digest(args), digest)
        args.d_model = 128
        self.assertNotEqual(config_digest(args), digest)
