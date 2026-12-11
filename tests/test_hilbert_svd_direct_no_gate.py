"""Verify that removing the horizon gate leaves direct prediction unchanged."""
import io
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from exp.exp_basic import ModelRegistry
from exp.exp_long_term_forecasting import Exp_Long_Term_Forecast
from models.HilbertSVDDirect import Model as GatedModel
from models.HilbertSVDDirectNoGate import Model
from utils.experiment_setting import make_setting


def config(**overrides):
    args = dict(model='HilbertSVDDirectNoGate', model_id='unit', seq_len=48,
                pred_len=12, enc_in=4, d_model=16, dropout=0., phase_energy=.9)
    args.update(overrides)
    return SimpleNamespace(**args)


class NoGateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def setUp(self):
        torch.manual_seed(2021)

    def history(self):
        t = torch.arange(48).reshape(1, 48, 1)
        periods = torch.tensor([9., 12., 16., 24.]).reshape(1, 1, 4)
        return torch.cos(2 * torch.pi * t / periods + torch.arange(3).reshape(3, 1, 1) * .3)

    def test_only_gate_is_removed_from_existing_model(self):
        gated = GatedModel(config()).eval()
        q, _ = torch.linalg.qr(torch.randn(4, 4))
        gated._store_basis(q, torch.tensor([3., 2., .1, .05]), 8, torch.zeros(4, 1))
        with torch.no_grad():
            gated.shared_predictor.decoder.weight.normal_(std=.1)
            gated.residual_predictor.decoder.weight.normal_(std=.1)
        model = Model(config()).eval()
        removed = {'gate_bias', 'gate_decay', 'horizon'}
        self.assertEqual(set(gated.state_dict()) - set(model.state_dict()), removed)
        model.load_state_dict({k: v for k, v in gated.state_dict().items() if k not in removed}, strict=True)
        x = self.history()
        actual, parts = model.forecast(x, return_components=True)
        _, gated_parts = gated.forecast(x, return_components=True)
        self.assertIs(parts['future_delta'], parts['learned_delta'])
        torch.testing.assert_close(parts['future_delta'], gated_parts['learned_delta'], atol=0, rtol=0)
        self.assertFalse(torch.allclose(parts['future_delta'], gated_parts['future_delta']))
        self.assertNotIn('prior_delta', parts)
        self.assertNotIn('gate', parts)
        self.assertFalse(hasattr(model, 'horizon_gate'))
        u = model.shared_basis[:, :model.rank]
        torch.testing.assert_close(parts['future_delta'], u @ parts['g_future'] + parts['e_future'])
        torch.testing.assert_close(u.T @ parts['e_future'], torch.zeros(3, 2, 12), atol=2e-6, rtol=0)
        last = model._phase_features(x)[1][..., -1:]
        torch.testing.assert_close(parts['future_phase'], last + parts['future_delta'].cumsum(-1))
        # With exactly the same weights, bypassing only the original gate
        # must match the complete new model, including amplitude and decoder.
        def bypass(d0, prior, last_phase):
            return d0, last_phase + d0.cumsum(-1), torch.ones_like(gated.horizon_gate())
        with patch.object(gated, 'integrate_phase', side_effect=bypass):
            torch.testing.assert_close(actual, gated(x), atol=0, rtol=0)

    def test_mean_initialization_retained_but_zero_heads_have_no_prior_fallback(self):
        x = self.history()
        model = Model(config(dropout=.5)).train()
        model.initialize_basis(x)
        _, p = model.forecast(x, return_components=True)
        expected = p['delta'].mean(-1, keepdim=True).expand_as(p['future_delta'])
        self.assertGreater(expected.abs().mean().item(), .1)
        torch.testing.assert_close(p['future_delta'], expected, atol=2e-6, rtol=1e-5)
        for head in (model.shared_predictor, model.residual_predictor):
            self.assertGreater(head.decoder.weight.abs().sum().item(), 0)
            with torch.no_grad():
                head.decoder.weight.zero_()
                head.decoder.bias.zero_()
        _, p = model.forecast(x, return_components=True)
        torch.testing.assert_close(p['future_delta'], torch.zeros_like(p['future_delta']), atol=0, rtol=0)
        last = model._phase_features(x)[1][..., -1:]
        torch.testing.assert_close(p['future_phase'], last.expand_as(p['future_phase']))

    def test_checkpoint_amp_and_constant_single_channel(self):
        for channels in (1, 4):
            cfg = config(enc_in=channels)
            model = Model(cfg).eval()
            x = torch.randn(3, 48, channels)
            model.initialize_basis(x)
            buffer = io.BytesIO()
            torch.save(model.state_dict(), buffer)
            buffer.seek(0)
            restored = Model(cfg).eval()
            restored.load_state_dict(torch.load(buffer, weights_only=True), strict=True)
            torch.testing.assert_close(restored(x), model(x), atol=0, rtol=0)
            with torch.autocast('cpu', dtype=torch.bfloat16):
                self.assertTrue(torch.isfinite(restored(x)).all())
            torch.testing.assert_close(restored(torch.ones_like(x)), torch.ones(3, 12, channels))

    def test_training_and_all_predictors_receive_gradients(self):
        model = Model(config())
        x, target = self.history(), torch.randn(3, 12, 4)
        optimizer = torch.optim.Adam(model.parameters(), lr=.003)
        parameters = [id(p) for p in model.parameters()]
        model.initialize_basis(x)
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

    def test_registry_full_training_calibration_and_checkpoint_names(self):
        class Histories:
            def __init__(self):
                self.indices = []
            def __len__(self):
                return 11
            def __getitem__(self, index):
                self.indices.append(index)
                return torch.randn(48, 4), None, None, None
        data = Histories()
        exp = Exp_Long_Term_Forecast.__new__(Exp_Long_Term_Forecast)
        exp.args = config(phase_init_batch_size=4, phase_init_samples=1)
        exp.model, exp.device = Model(exp.args), torch.device('cpu')
        exp._initialize_phase_basis(data)
        self.assertEqual(data.indices, list(range(11)))
        self.assertEqual(exp.model.basis_window_count.item(), 11)
        exp._initialize_phase_basis(data)
        self.assertEqual(data.indices, list(range(11)))
        self.assertIs(ModelRegistry(HilbertSVDDirectNoGate='HilbertSVDDirectNoGate')['HilbertSVDDirectNoGate'].Model, Model)
        self.assertTrue(make_setting(exp.args).startswith('HilbertSVDDirectNoGate_'))

    def test_all_horizons_and_calibration_guard(self):
        for seq_len, horizons in ((36, (24, 36, 48, 60)), (96, (96, 192, 336, 720))):
            for horizon in horizons:
                model = Model(config(seq_len=seq_len, pred_len=horizon))
                x = torch.randn(2, seq_len, 4)
                with self.assertRaisesRegex(RuntimeError, 'ALL training histories'):
                    model(x)
                model.initialize_basis(x)
                prediction = model(x)
                self.assertEqual(tuple(prediction.shape), (2, horizon, 4))
                self.assertTrue(torch.isfinite(prediction).all())


if __name__ == '__main__':
    unittest.main()
