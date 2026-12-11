"""Absolute phase predictions, mean initialization and unchanged integration."""
import io
from types import SimpleNamespace
import unittest

import torch

from exp.exp_basic import ModelRegistry
from exp.exp_long_term_forecasting import Exp_Long_Term_Forecast
from models.HilbertSVDDirect import Model, TemporalMLP
from utils.experiment_setting import make_setting


def config(**overrides):
    values = dict(model='HilbertSVDDirect', model_id='unit', seq_len=48,
                  pred_len=12, enc_in=4, d_model=16, dropout=0., phase_energy=.9)
    values.update(overrides)
    return SimpleNamespace(**values)


class DirectTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def setUp(self):
        torch.manual_seed(2021)

    def low_rank_model(self, **overrides):
        model = Model(config(**overrides))
        q, _ = torch.linalg.qr(torch.randn(4, 4))
        model._store_basis(q, torch.tensor([3., 2., .1, .05]), 8, torch.zeros(4, 1))
        self.assertEqual(model.rank, 2)
        return model

    def history(self):
        t = torch.arange(48).reshape(1, 48, 1)
        periods = torch.tensor([9., 12., 16., 24.]).reshape(1, 1, 4)
        offsets = torch.tensor([0., .3, .7]).reshape(3, 1, 1)
        return torch.cos(2 * torch.pi * t / periods + offsets)

    def test_mean_initialized_mlp_is_exact_with_dropout_and_can_learn(self):
        mlp = TemporalMLP(47, 12, 4, 16, .5)
        mlp.initialize_as_mean()
        x = torch.randn(3, 4, 47) + torch.arange(4).reshape(1, 4, 1)
        expected = x.mean(-1, keepdim=True).expand(3, 4, 12)
        for training in (True, False):
            mlp.train(training)
            torch.testing.assert_close(mlp(x), expected, atol=2e-6, rtol=1e-6)
        self.assertGreater(mlp.decoder.weight.abs().sum().item(), 0)
        optimizer = torch.optim.SGD(mlp.parameters(), lr=.01)
        loss = (mlp(x) - (expected + .25)).square().mean()
        loss.backward()
        self.assertGreater(mlp.time_embedding.weight.grad[0].abs().sum().item(), 0)
        self.assertGreater(mlp.encoder[1].weight.grad[0].abs().sum().item(), 0)
        optimizer.step()
        self.assertFalse(torch.allclose(mlp(x), expected))

    def test_initial_reconstruction_keeps_mean_speed_and_phase_advance(self):
        x = self.history()
        for training in (True, False):
            model = self.low_rank_model(dropout=.5)
            model.train(training)
            _, p = model.forecast(x, return_components=True)
            torch.testing.assert_close(p['g_future'], p['coefficients'].mean(-1, keepdim=True).expand_as(p['g_future']))
            torch.testing.assert_close(p['e_raw_future'], p['residual'].mean(-1, keepdim=True).expand_as(p['e_raw_future']))
            expected = p['prior_delta'].expand_as(p['learned_delta'])
            self.assertGreater(expected.abs().mean().item(), .1)
            torch.testing.assert_close(p['learned_delta'], expected, atol=2e-6, rtol=1e-5)
            torch.testing.assert_close(p['future_delta'], expected, atol=2e-6, rtol=1e-5)
            last = model._phase_features(x)[1][..., -1:]
            torch.testing.assert_close(p['future_phase'], last + expected.cumsum(-1), atol=2e-5, rtol=1e-5)
        self.assertFalse(any('gain' in key or 'component_gate' in key for key in model.state_dict()))

    def test_direct_absolute_heads_projection_blending_and_no_mean_shortcut(self):
        model = self.low_rank_model()
        with torch.no_grad():
            model.shared_predictor.decoder.weight.zero_()
            model.shared_predictor.decoder.bias.fill_(.7)
            model.residual_predictor.decoder.weight.zero_()
            model.residual_predictor.decoder.bias.fill_(-.2)
        x = self.history()
        _, p = model.forecast(x, return_components=True)
        u = model.shared_basis[:, :model.rank]
        projector = torch.eye(4) - u @ u.T
        torch.testing.assert_close(p['g_future'], torch.full_like(p['g_future'], .7))
        torch.testing.assert_close(p['e_raw_future'], torch.full_like(p['e_raw_future'], -.2))
        expected_shared = u @ p['g_future']
        expected_residual = projector @ p['e_raw_future']
        torch.testing.assert_close(p['shared_delta'], expected_shared)
        torch.testing.assert_close(p['e_future'], expected_residual, atol=1e-6, rtol=1e-5)
        torch.testing.assert_close(u.T @ p['e_future'], torch.zeros(3, 2, 12), atol=1e-6, rtol=0)
        torch.testing.assert_close(projector @ p['shared_delta'], torch.zeros(3, 4, 12), atol=1e-6, rtol=0)
        d0 = expected_shared + expected_residual
        torch.testing.assert_close(p['learned_delta'], d0)
        torch.testing.assert_close(p['future_delta'], p['gate'] * d0 + (1 - p['gate']) * p['prior_delta'])
        with torch.no_grad():
            model.shared_predictor.decoder.bias.zero_()
            model.residual_predictor.decoder.bias.zero_()
        _, p = model.forecast(x, return_components=True)
        torch.testing.assert_close(p['learned_delta'], torch.zeros_like(p['learned_delta']), atol=0, rtol=0)
        torch.testing.assert_close(p['future_delta'], (1 - p['gate']) * p['prior_delta'])

    def test_horizon_gate_decreases_and_increments_are_accumulated(self):
        model = Model(config(seq_len=96, pred_len=720))
        predicted = torch.randn(2, 4, 720)
        prior = torch.full((2, 4, 1), .3)
        last = torch.full((2, 4, 1), 2.)
        increments, phase, gate = model.integrate_phase(predicted, prior, last)
        self.assertTrue(((gate > 0) & (gate < 1)).all())
        self.assertTrue((gate[..., 1:] < gate[..., :-1]).all())
        torch.testing.assert_close(increments, gate * predicted + (1 - gate) * prior)
        torch.testing.assert_close(phase, last + increments.cumsum(-1))

    def test_checkpoint_cpu_amp_constant_and_single_channel(self):
        for channels in (1, 4):
            model = Model(config(enc_in=channels)).eval()
            x = torch.randn(3, 48, channels)
            model.initialize_basis(x)
            buffer = io.BytesIO()
            torch.save(model.state_dict(), buffer)
            buffer.seek(0)
            restored = Model(config(enc_in=channels)).eval()
            restored.load_state_dict(torch.load(buffer, weights_only=True), strict=True)
            torch.testing.assert_close(restored(x), model(x), atol=0, rtol=0)
            with torch.autocast('cpu', dtype=torch.bfloat16):
                output = restored(x)
            self.assertTrue(torch.isfinite(output).all())
            torch.testing.assert_close(restored(torch.ones_like(x)), torch.ones(3, 12, channels))

    def test_loss_reaches_all_predictors_and_training_reduces_it(self):
        model = self.low_rank_model()
        parameters = [id(p) for p in model.parameters()]
        optimizer = torch.optim.Adam(model.parameters(), lr=.003)
        x = self.history()
        target = torch.randn(3, 12, 4)
        initial = (model(x) - target).square().mean().item()
        for _ in range(30):
            optimizer.zero_grad()
            loss = (model(x) - target).square().mean()
            loss.backward()
            self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))
            optimizer.step()
        self.assertLess((model(x) - target).square().mean().item(), initial * .7)
        self.assertEqual(parameters, [id(p) for p in model.parameters()])
        for head in (model.shared_predictor, model.residual_predictor, model.amplitude_predictor, model.signal_decoder):
            self.assertGreater(head.decoder.weight.grad.abs().sum().item(), 0)
        self.assertGreater(model.gate_bias.grad.abs().item(), 0)
        self.assertGreater(model.gate_decay.grad.abs().item(), 0)

    def test_registry_full_training_calibration_and_checkpoint_names(self):
        class Histories:
            def __init__(self):
                self.indices = []
            def __len__(self):
                return 11
            def __getitem__(self, index):
                self.indices.append(index)
                return torch.randn(48, 4), None, None, None
        dataset = Histories()
        exp = Exp_Long_Term_Forecast.__new__(Exp_Long_Term_Forecast)
        exp.args = config(phase_init_batch_size=4, phase_init_samples=1)
        exp.model, exp.device = Model(exp.args), torch.device('cpu')
        exp._initialize_phase_basis(dataset)
        self.assertEqual(dataset.indices, list(range(11)))
        self.assertEqual(exp.model.basis_window_count.item(), 11)
        exp._initialize_phase_basis(dataset)
        self.assertEqual(dataset.indices, list(range(11)))
        self.assertIs(ModelRegistry(HilbertSVDDirect='HilbertSVDDirect')['HilbertSVDDirect'].Model, Model)
        self.assertTrue(make_setting(exp.args).startswith('HilbertSVDDirect_'))

    def test_all_requested_horizons_and_uncalibrated_guard(self):
        for seq_len, horizons in ((36, (24, 36, 48, 60)), (96, (96, 192, 336, 720))):
            for horizon in horizons:
                model = Model(config(seq_len=seq_len, pred_len=horizon))
                x = torch.randn(2, seq_len, 4)
                with self.assertRaisesRegex(RuntimeError, 'ALL training histories'):
                    model(x)
                model.initialize_basis(x)
                output = model(x)
                self.assertEqual(tuple(output.shape), (2, horizon, 4))
                self.assertTrue(torch.isfinite(output).all())


if __name__ == '__main__':
    unittest.main()
