"""Training-only calibration checks for the standard long-term experiment."""

from types import SimpleNamespace
import unittest

import torch

from exp.exp_basic import ModelRegistry
from exp.exp_long_term_forecasting import Exp_Long_Term_Forecast
from models.HilbertSVDDirect import Model


class TrainingHistories:
    def __init__(self):
        self.requested_indices = []

    def __len__(self):
        return 10

    def __getitem__(self, index):
        self.requested_indices.append(index)
        time = torch.arange(24).reshape(-1, 1)
        phase = time / torch.tensor([2.0, 3.0, 4.0]) + index * 0.1
        # Labels are deliberately unusable: calibration must only read x.
        return phase.cos(), None, None, None


class ExperimentCalibrationTests(unittest.TestCase):
    def make_experiment(self):
        cfg = SimpleNamespace(task_name='long_term_forecast', seq_len=24,
                              pred_len=8, enc_in=3, d_model=8, dropout=0.0)
        experiment = Exp_Long_Term_Forecast.__new__(Exp_Long_Term_Forecast)
        # A legacy sample count must never limit the full training traversal.
        experiment.args = SimpleNamespace(model='HilbertSVDDirect', phase_init_samples=1, phase_init_batch_size=4)
        experiment.model = Model(cfg)
        experiment.device = torch.device('cpu')
        return experiment

    def test_calibration_uses_every_training_window_once(self):
        experiment = self.make_experiment()
        training_data = TrainingHistories()
        experiment._initialize_phase_basis(training_data)
        self.assertEqual(training_data.requested_indices, list(range(10)))
        self.assertEqual(experiment.model.basis_window_count.item(), 10)
        self.assertGreaterEqual(experiment.model.captured_energy.item(), experiment.model.energy_threshold)
        original_basis = experiment.model.shared_basis.clone()
        experiment._initialize_phase_basis(training_data)
        self.assertEqual(training_data.requested_indices, list(range(10)))
        torch.testing.assert_close(experiment.model.shared_basis, original_basis)
        experiment.model.eval()
        output = experiment.model(torch.randn(2, 24, 3))
        self.assertEqual(tuple(output.shape), (2, 8, 3))

    def test_calibration_initializes_wrapped_original_module(self):
        experiment = self.make_experiment()
        experiment.model = torch.nn.DataParallel(experiment.model)
        experiment._initialize_phase_basis(TrainingHistories())
        self.assertGreater(experiment.model.module.rank, 0)
        self.assertTrue(torch.isfinite(experiment.model(torch.randn(2, 24, 3))).all())

    def test_other_models_skip_phase_calibration(self):
        experiment = self.make_experiment()
        experiment.args.model = 'DLinear'
        experiment._initialize_phase_basis(None)
        self.assertEqual(experiment.model.rank, 0)

    def test_full_calibration_rejects_empty_data_and_invalid_batch_size(self):
        experiment = self.make_experiment()
        with self.assertRaisesRegex(ValueError, 'No training windows'):
            experiment._initialize_phase_basis([])
        experiment.args.phase_init_batch_size = 0
        with self.assertRaisesRegex(ValueError, 'phase_init_batch_size'):
            experiment._initialize_phase_basis(TrainingHistories())

    def test_registry_defers_unselected_model_dependencies(self):
        registry = ModelRegistry(HilbertSVDDirect='HilbertSVDDirect', Unselected='does_not_exist')
        self.assertIs(registry['HilbertSVDDirect'].Model, Model)
        self.assertEqual(dict.__getitem__(registry, 'Unselected'), 'does_not_exist')


if __name__ == '__main__':
    unittest.main()
