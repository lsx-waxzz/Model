"""HilbertSVD v1: fixed EMA bands, calibrated bases and causal scale messages."""
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from models.HilbertSVDDirect import Model as DirectModel, TemporalMLP


class JointHead(TemporalMLP):
    def __init__(self, history, horizon, channels, hidden, dropout, chunk=32):
        super().__init__(history + 1, horizon, channels, hidden, dropout)
        self.history, self.horizon, self.chunk = history, horizon, chunk
        self.initialize_as_mean()
        with torch.no_grad():
            self.time_embedding.weight[0, :history].fill_(1 / history)
            self.time_embedding.weight[0, history].zero_()

    def _chunk(self, embedding, message, weight, bias):
        z = embedding.unsqueeze(-2) + message.unsqueeze(-1) * self.time_embedding.weight[:, -1]
        z = z + self.encoder(z)
        return torch.einsum('bqhd,hd->bqh', z, weight) + bias

    def forward(self, hist, msg):
        embedding = F.linear(hist, self.time_embedding.weight[:, :self.history],
                             self.time_embedding.bias) + self.token_embedding[:hist.size(1)]
        outputs = []
        for start in range(0, self.horizon, self.chunk):
            end = min(start + self.chunk, self.horizon)
            inputs = (embedding, msg[..., start:end], self.decoder.weight[start:end],
                      self.decoder.bias[start:end])
            # Recompute hidden activations in backward; chunking alone would
            # retain the entire B*Q*H*d activation graph during training.
            if self.training and torch.is_grad_enabled():
                outputs.append(checkpoint(self._chunk, *inputs, use_reentrant=False))
            else:
                outputs.append(self._chunk(*inputs))
        return torch.cat(outputs, dim=-1)


class Model(nn.Module):
    use_gate = True
    _check_input = DirectModel._check_input
    _phase_features = DirectModel._phase_features

    def __init__(self, configs):
        super().__init__()
        self.seq_len, self.pred_len, self.enc_in = configs.seq_len, configs.pred_len, configs.enc_in
        self.eps = 1e-5
        self.energy_threshold = float(getattr(configs, 'phase_energy', .9))
        self.use_svd = bool(getattr(configs, 'use_svd', True))
        self.use_cross_scale = bool(getattr(configs, 'use_cross_scale', True))
        self.K = int(getattr(configs, 'ema_scales', 4))
        betas = getattr(configs, 'ema_betas', None)
        if betas is None:
            betas = {3: [.05, .10], 4: [.02, .05, .10]}.get(self.K)
        if self.K < 2 or betas is None or len(betas) != self.K - 1 or not all(0 < b <= 1 for b in betas):
            raise ValueError('Supply K-1 EMA betas; defaults exist only for K=3/4')
        betas = list(betas)
        if any(a >= b for a, b in zip(betas, betas[1:])):
            raise ValueError('EMA betas must be strictly increasing (slow to fast)')
        if self.seq_len < 3 or self.pred_len < 1 or self.enc_in < 1 or not 0 < self.energy_threshold <= 1:
            raise ValueError('Invalid model dimensions/energy')
        d, dropout = getattr(configs, 'd_model', 64), getattr(configs, 'dropout', .1)
        chunk = int(getattr(configs, 'joint_chunk_size', 32))
        if chunk < 1:
            raise ValueError('joint_chunk_size must be positive')
        self.config_record = dict(seq_len=self.seq_len, pred_len=self.pred_len, enc_in=self.enc_in,
                                  d_model=d, dropout=dropout, phase_energy=self.energy_threshold,
                                  ema_scales=self.K, ema_betas=list(betas), eps=self.eps,
                                  spans=[2 / b - 1 for b in betas], use_svd=self.use_svd,
                                  use_cross_scale=self.use_cross_scale, use_gate=self.use_gate,
                                  joint_chunk_size=chunk,
                                  channel_order=getattr(configs, 'channel_order', None))
        self.register_buffer('betas', torch.tensor(betas))
        self.register_buffer('spans', 2 / self.betas - 1)
        self.register_buffer('horizon', torch.arange(1, self.pred_len + 1).float())
        self.register_buffer('shared_basis', torch.zeros(self.K, self.enc_in, self.enc_in))
        self.register_buffer('selected_rank', torch.zeros(self.K, dtype=torch.long))
        self.register_buffer('captured_energy', torch.zeros(self.K))
        self.register_buffer('basis_phase_mean', torch.zeros(self.K, self.enc_in, 1))
        self.register_buffer('basis_window_count', torch.tensor(0, dtype=torch.long))
        self.shared_predictors = nn.ModuleList([
            JointHead(self.seq_len - 1, self.pred_len, self.enc_in, d, dropout, chunk) for _ in betas + [0]])
        self.residual_predictors = nn.ModuleList([
            TemporalMLP(self.seq_len - 1, self.pred_len, self.enc_in, d, dropout)
            for _ in range(self.K) if self.use_svd])
        for head in self.residual_predictors:
            head.initialize_as_mean()
        self.amplitude_predictor = TemporalMLP(self.seq_len, self.pred_len, self.enc_in, d, dropout)
        self.signal_decoder = TemporalMLP(self.seq_len + 4 * self.pred_len, self.pred_len,
                                         self.enc_in, d, dropout)
        nn.init.normal_(self.signal_decoder.decoder.weight, std=.01)
        if self.use_gate:
            self.gate_bias = nn.Parameter(torch.tensor(2.))
            self.gate_decay = nn.Parameter(torch.tensor(0.))

    def get_extra_state(self):
        return self.config_record

    def set_extra_state(self, state):
        for key in ('seq_len', 'pred_len', 'enc_in', 'd_model', 'dropout', 'phase_energy',
                    'ema_scales', 'ema_betas', 'use_svd', 'use_cross_scale', 'use_gate'):
            if state[key] != self.config_record[key]:
                raise ValueError('Checkpoint configuration mismatch: ' + key)
        self.config_record = state

    def split_scales(self, delta):
        smooth = []
        for beta in self.betas:
            # Parallel prefix evaluation of y[t]=(1-beta)y[t-1]+beta*x[t].
            # The first item is the real first increment, not zero padding.
            y = torch.cat([delta[..., :1], beta * delta[..., 1:]], -1)
            offset, factor = 1, 1 - beta
            while offset < delta.size(-1):
                y = torch.cat([y[..., :offset], y[..., offset:] + factor * y[..., :-offset]], -1)
                factor = factor * factor
                offset *= 2
            smooth.append(y)
        return [smooth[0]] + [b - a for a, b in zip(smooth, smooth[1:])] + [delta - smooth[-1]]

    @torch.no_grad()
    def calibrate(self, train_series, batch_size=32):
        series = torch.as_tensor(train_series, dtype=torch.float32)
        if series.ndim != 2 or series.size(1) != self.enc_in or len(series) < self.seq_len:
            raise ValueError('train_series must be [N,C], N >= L')
        if not torch.isfinite(series).all() or batch_size < 1:
            raise ValueError('Nonfinite train_series or invalid batch size')
        windows = series.unfold(0, self.seq_len, 1).transpose(1, 2)
        return self.initialize_basis_from_batches(windows.split(batch_size))

    @torch.no_grad()
    def initialize_basis_from_batches(self, batches):
        if not self.use_svd or bool((self.selected_rank > 0).all()):
            return self.selected_rank.tolist()
        scatter = torch.zeros(self.K, self.enc_in, self.enc_in, dtype=torch.float64)
        means = torch.zeros(self.K, self.enc_in, 1, dtype=torch.float64)
        columns = windows = 0
        for histories in batches:
            histories = histories.to(self.betas.device, dtype=torch.float32)
            with torch.autocast(device_type=histories.device.type, enabled=False):
                bands = self.split_scales(self._phase_features(histories)[2])
            count = histories.size(0) * (self.seq_len - 1)
            for k, band in enumerate(bands):
                matrix = band.permute(1, 0, 2).reshape(self.enc_in, -1).cpu().double()
                if not torch.isfinite(matrix).all():
                    raise ValueError('Nonfinite training histories')
                mean = matrix.mean(1, keepdim=True)
                centered, diff = matrix - mean, mean - means[k]
                scatter[k].addmm_(centered, centered.T)
                if columns:
                    scatter[k].addmm_(diff, diff.T, alpha=columns * count / (columns + count))
                means[k].add_(diff, alpha=count / (columns + count))
            columns += count
            windows += histories.size(0)
        if not windows:
            raise ValueError('No calibration histories')
        for k in range(self.K):
            values, vectors = torch.linalg.eigh(scatter[k])
            energy, vectors = values.flip(0).clamp_min(0), vectors.flip(1)
            if energy.sum() == 0:
                vectors, rank, captured = torch.eye(self.enc_in, dtype=torch.float64), 1, 1.
            else:
                cumulative = energy.cumsum(0) / energy.sum()
                rank = min(int((cumulative < self.energy_threshold).sum()) + 1, self.enc_in)
                captured = cumulative[rank - 1]
            basis = vectors[:, :rank]
            signs = basis[basis.abs().argmax(0), torch.arange(rank)].sign()
            self.shared_basis[k].zero_()
            self.shared_basis[k, :, :rank].copy_(basis * signs)
            self.selected_rank[k] = rank
            self.captured_energy[k] = captured
        self.basis_phase_mean.copy_(means)
        self.basis_window_count.fill_(windows)
        return self.selected_rank.tolist()

    def forecast(self, x, return_components=False):
        if self.use_svd and not bool((self.selected_rank > 0).all()):
            raise RuntimeError('Calibrate on the training series or load a calibrated checkpoint first')
        # All Hilbert/phase/projection computations and predictions use FP32,
        # including when the calling experiment has enabled AMP.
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
            normalized = ((x.float() - mean) / scale).transpose(1, 2)
            features = torch.cat([normalized, log_hat, phi.sin(), phi.cos(), d_hat], -1)
            y = self.signal_decoder(features) * (amplitude.amax(-1, keepdim=True) > self.eps)
            y = y.transpose(1, 2) * scale + mean
        if return_components:
            return y, dict(delta=delta, bands=bands, scales=diagnostics, learned_delta=d0,
                           future_delta=d_hat, future_phase=phi, gate=gate, decoder_input=features)
        return y

    def forward(self, x, x_mark_enc=None, x_dec=None, x_mark_dec=None, mask=None):
        return self.forecast(x)
