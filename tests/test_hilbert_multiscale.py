"""Numerical contracts from HilbertSVD_v1_spec (4).md."""
import io
from types import SimpleNamespace
import unittest

import torch

from models.HilbertSVDMultiscale import JointHead, Model
from models.HilbertSVDMultiscaleNoGate import Model as NoGate


def config(**updates):
    values = dict(seq_len=12, pred_len=6, enc_in=4, d_model=8, dropout=0., phase_energy=.9,
                  joint_chunk_size=2)
    values.update(updates)
    return SimpleNamespace(**values)


class MultiscaleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        torch.manual_seed(2021)

    def test_ema_recurrence_and_telescoping(self):
        for length in (36, 96, 720):
            model = Model(config(seq_len=length))
            delta = torch.randn(2, 4, length - 1)
            smooth = []
            for beta in model.betas:
                values = [delta[..., 0]]
                for t in range(1, length - 1):
                    values.append((1 - beta) * values[-1] + beta * delta[..., t])
                smooth.append(torch.stack(values, -1))
            expected = [smooth[0], smooth[1] - smooth[0], smooth[2] - smooth[1], delta - smooth[2]]
            actual = model.split_scales(delta)
            for a, b in zip(actual, expected):
                torch.testing.assert_close(a, b, atol=3e-6, rtol=1e-5)
            torch.testing.assert_close(sum(actual), delta)

    def test_calibration_matches_dense_centered_svd(self):
        model = Model(config())
        series = torch.randn(31, 4)
        model.calibrate(series, batch_size=3)
        windows = series.unfold(0, 12, 1).transpose(1, 2)
        bands = model.split_scales(model._phase_features(windows)[2])
        self.assertEqual(model.basis_window_count.item(), 20)
        for k, band in enumerate(bands):
            matrix = band.permute(1, 0, 2).reshape(4, -1).double()
            matrix -= matrix.mean(1, keepdim=True)
            u, s, _ = torch.linalg.svd(matrix, full_matrices=False)
            rank = int((s.square().cumsum(0) / s.square().sum() < .9).sum()) + 1
            self.assertEqual(rank, model.selected_rank[k].item())
            basis = model.shared_basis[k, :, :rank].double()
            torch.testing.assert_close(basis @ basis.T, u[:, :rank] @ u[:, :rank].T)
            self.assertTrue(bool((basis[basis.abs().argmax(0), torch.arange(rank)] >= 0).all()))

    def test_mean_initialization_local_message_and_gradients(self):
        head = JointHead(11, 6, 4, 8, 0., chunk=2)
        hist, msg = torch.randn(2, 3, 11), torch.randn(2, 3, 6)
        torch.testing.assert_close(head(hist, msg), hist.mean(-1, keepdim=True).expand(-1, -1, 6))
        with torch.no_grad():
            head.decoder.weight.normal_(std=.1)
        head.eval()
        changed = msg.clone()
        changed[..., 2] += 3
        diff = head(hist, changed) - head(hist, msg)
        self.assertGreater(diff[..., 2].abs().sum().item(), 0)
        torch.testing.assert_close(diff[..., [0, 1, 3, 4, 5]], torch.zeros_like(diff[..., [0, 1, 3, 4, 5]]))
        # The efficient factorization equals literal concatenation per step.
        literal = torch.cat([hist.unsqueeze(2).expand(-1, -1, 6, -1), msg.unsqueeze(-1)], -1)
        z = head.time_embedding(literal) + head.token_embedding[:3].unsqueeze(1)
        expected = torch.einsum('bqhd,hd->bqh', z + head.encoder(z), head.decoder.weight) + head.decoder.bias
        torch.testing.assert_close(head(hist, msg), expected)
        head.train()
        head(hist, msg).sum().backward()
        self.assertTrue(torch.isfinite(head.time_embedding.weight.grad).all())

    def test_full_model_messages_orthogonality_decoder_and_no_gate(self):
        model = Model(config())
        model.calibrate(torch.randn(35, 4), 4)
        with torch.no_grad():
            for head in model.shared_predictors:
                head.decoder.weight.normal_(std=.1)
        x = torch.randn(2, 12, 4)
        y, parts = model.forecast(x, return_components=True)
        self.assertEqual(tuple(y.shape), (2, 6, 4))
        accumulator = torch.zeros(2, 4, 6)
        for k, item in enumerate(parts['scales']):
            basis = model.shared_basis[k, :, :model.selected_rank[k]]
            torch.testing.assert_close(item['msg'], basis.T @ accumulator)
            torch.testing.assert_close(basis.T @ item['residual_hat'], torch.zeros(2, basis.size(1), 6), atol=2e-6, rtol=0)
            change = torch.diff(torch.cat([item['hist'][..., -1:], item['pred']], -1), dim=-1)
            accumulator += basis @ change
        amplitude, _, _, mean, scale = model._phase_features(x)
        log = amplitude.clamp_min(model.eps).log()
        log_future = (log[..., -1:] + model.amplitude_predictor(log)).clamp(-12, 12)
        expected = torch.cat([((x - mean) / scale).transpose(1, 2), log_future,
                              parts['future_phase'].sin(), parts['future_phase'].cos(), parts['future_delta']], -1)
        torch.testing.assert_close(parts['decoder_input'], expected)
        self.assertNotIn('decoder_feature_scale', model.state_dict())
        # Gradient in a faster prediction must reach a slower shared head.
        gradient = torch.autograd.grad(parts['scales'][-1]['pred'].sum(),
                                       model.shared_predictors[0].decoder.weight, retain_graph=True)[0]
        self.assertGreater(gradient.abs().sum().item(), 0)
        y.square().mean().backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None))
        no_gate = NoGate(config())
        state = model.state_dict()
        state.pop('gate_bias')
        state.pop('gate_decay')
        state['_extra_state'] = dict(state['_extra_state'], use_gate=False)
        no_gate.load_state_dict(state)
        _, other = no_gate.forecast(x, return_components=True)
        torch.testing.assert_close(other['learned_delta'], parts['learned_delta'])
        torch.testing.assert_close(other['future_delta'], other['learned_delta'], atol=0, rtol=0)
        self.assertEqual(sum(p.numel() for p in model.parameters()) - sum(p.numel() for p in no_gate.parameters()), 2)

    def test_constant_univariate_ablation_and_checkpoint(self):
        model = Model(config(enc_in=1))
        with self.assertRaises(RuntimeError):
            model(torch.ones(1, 12, 1))
        model.calibrate(torch.ones(30, 1))
        torch.testing.assert_close(model.shared_basis, torch.ones(4, 1, 1))
        torch.testing.assert_close(model(torch.ones(2, 12, 1) * 7), torch.ones(2, 6, 1) * 7)
        stream = io.BytesIO()
        torch.save(model.state_dict(), stream)
        stream.seek(0)
        restored = Model(config(enc_in=1))
        restored.load_state_dict(torch.load(stream, weights_only=False))
        x = torch.randn(2, 12, 1)
        torch.testing.assert_close(model(x), restored(x))
        for svd in (False, True):
            for cross in (False, True):
                ablated = Model(config(use_svd=svd, use_cross_scale=cross, ema_scales=3))
                if svd:
                    ablated.calibrate(torch.randn(20, 4))
                self.assertTrue(torch.isfinite(ablated(torch.randn(2, 12, 4))).all())


if __name__ == '__main__':
    unittest.main()
