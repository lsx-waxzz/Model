"""Full multiscale model with no raw-history input to the final decoder."""
import torch
from torch import nn
from torch.nn import functional as F

if __package__:
    from .HilbertSVDMultiscale import Model as MultiscaleModel
else:
    from HilbertSVDMultiscale import Model as MultiscaleModel


class Model(MultiscaleModel):
    def __init__(self, configs):
        super().__init__(configs)
        original = self.signal_decoder.time_embedding
        # Keep every surviving parameter at the same seed initialization as
        # the full model. Remove history columns, not merely mask their values.
        # This does not load trained baseline weights or advance the RNG.
        with torch.random.fork_rng(devices=[]):
            reduced = nn.Linear(4 * self.pred_len, original.out_features)
        with torch.no_grad():
            reduced.weight.copy_(original.weight[:, self.seq_len:])
            reduced.bias.copy_(original.bias)
        self.signal_decoder.time_embedding = reduced
        self.config_record.update(decoder_history=False, decoder_input_dim=4 * self.pred_len,
                                  decoder_initialization='same-seed full model with history columns removed')

    def set_extra_state(self, state):
        if state.get('decoder_history') is not False or state.get('decoder_input_dim') != 4 * self.pred_len:
            raise ValueError('Checkpoint must be a no-history-decoder model')
        super().set_extra_state(state)

    def forecast(self, x, return_components=False):
        if self.use_svd and not bool((self.selected_rank > 0).all()):
            raise RuntimeError('Calibrate on the training series or load a calibrated checkpoint first')
        with torch.autocast(device_type=x.device.type, enabled=False):
            amplitude, phase, delta, mean, scale = self._phase_features(x.float())
            bands = self.split_scales(delta)
            acc = delta.new_zeros(x.size(0), self.enc_in, self.pred_len)
            d0 = torch.zeros_like(acc)
            diagnostics = []
            ranks = self.selected_rank.tolist()
            for k, band in enumerate(bands):
                basis = self.shared_basis[k, :, :ranks[k]] if self.use_svd else None
                hist = basis.T @ band if self.use_svd else band
                msg = (basis.T @ acc if self.use_svd else acc) if self.use_cross_scale else hist.new_zeros(
                    hist.size(0), hist.size(1), self.pred_len)
                pred = self.shared_predictors[k](hist, msg)
                if self.use_svd:
                    residual = band - basis @ hist
                    raw = self.residual_predictors[k](residual)
                    residual_hat = raw - basis @ (basis.T @ raw)
                    band_hat = basis @ pred + residual_hat
                else:
                    residual = residual_hat = None
                    band_hat = pred
                d0 = d0 + band_hat
                if self.use_cross_scale and k + 1 < self.K:
                    change = torch.diff(torch.cat([hist[..., -1:], pred], -1), dim=-1)
                    acc = acc + (basis @ change if self.use_svd else change)
                if return_components:
                    diagnostics.append(dict(hist=hist, msg=msg, pred=pred, residual=residual,
                                            residual_hat=residual_hat, band_hat=band_hat))
            if self.use_gate:
                gate = torch.sigmoid(self.gate_bias - F.softplus(self.gate_decay) * self.horizon / self.seq_len)
                d_hat = gate * d0 + (1 - gate) * delta.mean(-1, keepdim=True)
            else:
                gate, d_hat = torch.ones_like(self.horizon), d0
            phi = phase[..., -1:] + d_hat.cumsum(-1)
            log_a = amplitude.clamp_min(self.eps).log()
            log_hat = (log_a[..., -1:] + self.amplitude_predictor(log_a)).clamp(-12, 12)
            features = torch.cat([log_hat, phi.sin(), phi.cos(), d_hat], -1)
            y = self.signal_decoder(features) * (amplitude.amax(-1, keepdim=True) > self.eps)
            y = y.transpose(1, 2) * scale + mean
        if return_components:
            return y, dict(delta=delta, bands=bands, scales=diagnostics, learned_delta=d0,
                           future_delta=d_hat, future_phase=phi, gate=gate, decoder_input=features)
        return y
