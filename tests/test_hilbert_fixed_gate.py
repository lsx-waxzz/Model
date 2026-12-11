import io
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from exp.exp_long_term_forecasting import Exp_Long_Term_Forecast
from models.HilbertSVDDirect import Model as Original
from models.HilbertSVDDirectFixedGate import Model
from scripts.run_hilbert_fixed_gate import command_for, main, plan_jobs, run_groups
from utils.experiment_setting import make_setting


def config(**updates):
    values = dict(model='HilbertSVDDirectFixedGate', model_id='unit', seq_len=96,
                  pred_len=24, enc_in=3, d_model=8, dropout=0., phase_energy=.7)
    values.update(updates)
    return SimpleNamespace(**values)


class FixedGateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_gate_independent_of_history_length_and_trainable(self):
        reference = Model(config(pred_len=720)).horizon_gate()
        for length in (96, 192, 336, 720):
            model = Model(config(seq_len=length, pred_len=720))
            torch.testing.assert_close(model.horizon_gate(), reference, rtol=0, atol=0)
            gate = model.horizon_gate()
            self.assertTrue((gate[..., 1:] < gate[..., :-1]).all())
            gate.sum().backward()
            for parameter in (model.gate_bias, model.gate_log_temperature):
                self.assertTrue(torch.isfinite(parameter.grad))
                self.assertNotEqual(parameter.grad.item(), 0)

    def test_original_equivalence_at_matching_effective_temperature(self):
        for length in (96, 192):
            torch.manual_seed(2021)
            old = Original(config(seq_len=length))
            torch.manual_seed(2021)
            new = Model(config(seq_len=length))
            with torch.no_grad():
                new.gate_log_temperature.fill_(math.log(length / math.log(2)))
                # Move phase heads away from the mean prior to exercise the gate.
                old.shared_predictor.decoder.bias.fill_(.2)
                new.shared_predictor.decoder.bias.fill_(.2)
            x = torch.randn(2, length, 3)
            old.initialize_basis(x)
            new.initialize_basis(x)
            old_pred, new_pred = old(x), new(x)
            torch.testing.assert_close(old_pred, new_pred, rtol=1e-5, atol=2e-6)
            old_pred.square().mean().backward()
            new_pred.square().mean().backward()
            old_params = dict(old.named_parameters())
            for name, parameter in new.named_parameters():
                self.assertTrue(torch.isfinite(parameter.grad).all())
                if name in old_params:
                    torch.testing.assert_close(old_params[name].grad, parameter.grad, rtol=1e-4, atol=2e-5)

    def test_temperature_updates_controls_decay_and_survives_checkpoint(self):
        model = Model(config(pred_len=720))
        self.assertAlmostEqual(model.gate_log_temperature.exp().item(), 96, places=4)
        self.assertIn('gate_log_temperature', dict(model.named_parameters()))
        self.assertNotIn('gate_log_temperature', dict(model.named_buffers()))
        before = model.horizon_gate().detach().clone()
        initial = model.gate_log_temperature.detach().clone()
        optimizer = torch.optim.Adam([model.gate_log_temperature], lr=.01)
        # Increase the gate weights: learned temperature should rise.
        (-model.horizon_gate().mean()).backward()
        optimizer.step()
        self.assertGreater(model.gate_log_temperature.item(), initial.item())
        self.assertTrue((model.horizon_gate() > before).all())
        self.assertTrue((model.horizon_gate()[..., 1:] < model.horizon_gate()[..., :-1]).all())
        buffer = io.BytesIO()
        torch.save(model.state_dict(), buffer)
        buffer.seek(0)
        restored = Model(config(pred_len=720))
        restored.load_state_dict(torch.load(buffer, weights_only=True))
        torch.testing.assert_close(restored.horizon_gate(), model.horizon_gate(), rtol=0, atol=0)
        self.assertNotIn('phase_gate_scale', model.state_dict())
        self.assertNotIn('gate_decay', model.state_dict())
        self.assertTrue(make_setting(config()).startswith('HilbertSVDDirectFixedGate_'))
        # Prediction length also cannot rescale the gate at a shared horizon.
        short = Model(config(pred_len=24))
        long = Model(config(pred_len=720))
        torch.testing.assert_close(short.horizon_gate(), long.horizon_gate()[..., :24])

    def test_full_grid_and_invalid_short_dataset(self):
        args = SimpleNamespace(datasets=['ETTh1', 'NN5'], seq_lens=[96, 192, 336, 720],
                               pred_lens=[96, 192, 336, 720])
        jobs = plan_jobs(args, {'ETTh1': {'split': [8640, 2880, 2880]},
                                'NN5': {'split': [553, 80, 158]}})
        self.assertEqual(len(jobs), 32)
        self.assertTrue(all(not j['skip_reason'] for j in jobs[:16]))
        self.assertTrue(all(j['skip_reason'] for j in jobs[16:]))

    def test_existing_run_is_rejected_without_touching_artifacts(self):
        with TemporaryDirectory() as tmp:
            directory = Path(tmp) / 'logs/HilbertSVDDirectFixedGate/existing'
            directory.mkdir(parents=True)
            marker = directory / 'summary.csv'
            marker.write_text('keep existing results')
            with patch('scripts.run_hilbert_fixed_gate.ROOT', Path(tmp)), \
                    patch('sys.stderr', io.StringIO()), \
                    patch('scripts.run_hilbert_fixed_gate.inspect_data') as inspect:
                with self.assertRaises(SystemExit) as error:
                    main(['--run-id', 'existing'])
                self.assertEqual(error.exception.code, 2)
                inspect.assert_not_called()
            self.assertEqual(marker.read_text(), 'keep existing results')

    def test_launch_command_isolates_outputs_and_keeps_current_parameters(self):
        args = SimpleNamespace(epochs=50, patience=10, gpu=0, cpu=False, seed=2021,
                               threads=2, plot_count=8)
        job = dict(id='ECL_L720_H336', dataset='ECL', seq_len=720, pred_len=336)
        with patch.dict('os.environ', {'MODEL': 'wrong', 'AUTO_SEARCH': '1', 'BATCH_SIZE': '999'}):
            cmd = command_for(args, job, Path('/tmp/new/logs'), Path('/tmp/new/plots'))
        for flag, value in {'model': 'HilbertSVDDirectFixedGate', 'seq_len': '720',
                            'pred_len': '336', 'batch_size': '16',
                            'phase_energy': '0.7', 'learning_rate': '0.001',
                            'results_dir': '/tmp/new/logs/metrics',
                            'test_results_dir': '/tmp/new/plots'}.items():
            self.assertEqual(cmd[cmd.index('--' + flag) + 1], value)
        self.assertIn('--metrics_only', cmd)
        self.assertNotIn('--search', cmd)
        self.assertNotIn('--phase_gate_scale', cmd)

    def test_multiple_datasets_actually_overlap_and_failed_result_does_not_stop_group(self):
        barrier = threading.Barrier(3, timeout=5)
        lock = threading.Lock()
        active, observed, results = set(), [], []
        jobs = [dict(dataset=name, index=i) for name in ('A', 'B', 'C') for i in range(2)]

        def execute(job):
            with lock:
                self.assertNotIn(job['dataset'], active)
                active.add(job['dataset'])
                observed.append(len(active))
            barrier.wait()
            with lock:
                active.remove(job['dataset'])
            return dict(job, status='failed' if job['index'] == 0 else 'complete')

        run_groups(jobs, 3, execute, results.append)
        self.assertEqual(max(observed), 3)
        self.assertEqual(len(results), 6)
        for name in ('A', 'B', 'C'):
            self.assertEqual([r['index'] for r in results if r['dataset'] == name], [0, 1])

    def test_streaming_metrics_with_real_plots_and_unequal_batches(self):
        class Forecast(torch.nn.Module):
            def forward(self, x, *args):
                return x[:, -2:] * .8

        batches = []
        for size, offset in ((2, 1), (1, 8)):
            x = torch.arange(size * 3 * 2, dtype=torch.float32).reshape(size, 3, 2) + offset
            batches.append((x, x + .4, torch.zeros(size, 3, 1), torch.zeros(size, 3, 1)))
        expected_mse = np.mean(np.concatenate([
            (b[0][:, -2:].numpy() * .8 - b[1][:, -2:].numpy()) ** 2 for b in batches]))
        with TemporaryDirectory() as tmp:
            exp = Exp_Long_Term_Forecast.__new__(Exp_Long_Term_Forecast)
            exp.args = SimpleNamespace(metrics_only=True, stream_test_plot_count=8,
                                       use_dtw=False, pred_len=2, label_len=1, use_amp=False,
                                       features='M', inverse=False, results_dir=tmp,
                                       test_results_dir=str(Path(tmp) / 'plots'))
            exp.model, exp.device = Forecast(), torch.device('cpu')
            exp._get_data = lambda flag: (SimpleNamespace(scale=False), batches)
            exp.test('stream')
            metrics = np.load(Path(tmp) / 'stream/metrics.npy')
            self.assertAlmostEqual(metrics[1], expected_mse, places=5)
            self.assertEqual(len(list(Path(tmp).rglob('*.pdf'))), 2)
            self.assertFalse(list(Path(tmp).rglob('pred.npy')))
            import matplotlib.pyplot as plt
            self.assertEqual(plt.get_fignums(), [])


if __name__ == '__main__':
    unittest.main()
