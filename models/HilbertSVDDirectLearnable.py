"""HilbertSVDDirect with jointly learned energy threshold and continuous rank.

Calibrate the FULL SVD basis on training histories only. Two differentiable
ordered masks control its energy cutoff and rank; B=U*sqrt(mask) replaces U_r.
The soft operator B B.T is not an orthogonal projector. No rounding or slicing
of learned scalars occurs in the forecasting graph, including evaluation.
"""

import math

import torch
from torch import nn
from torch.nn import functional as F


def analytic_signal(x, dim=-1):
    """FFT Hilbert transform: return x + 1j * Hilbert(x), without SciPy.

    Keep DC and (for even lengths) Nyquist, double positive frequencies,
    and remove negative frequencies. FFT runs in float32 for AMP safety.
    """
    if x.is_complex() or not x.is_floating_point():
        raise ValueError("analytic_signal expects a real floating-point tensor")
    length = x.size(dim)
    if length < 2:
        raise ValueError("Hilbert transform requires at least two time steps")
    spectrum = torch.fft.fft(x.float(), dim=dim)
    multiplier = spectrum.real.new_zeros(length)
    multiplier[0] = 1
    multiplier[1:(length + 1) // 2] = 2
    if length % 2 == 0:
        multiplier[length // 2] = 1
    shape = [1] * x.ndim
    shape[dim] = length
    return torch.fft.ifft(spectrum * multiplier.reshape(shape), dim=dim)


class TemporalMLP(nn.Module):
    """Time embedding + mode/channel embedding + MLP horizon decoder."""

    def __init__(self, seq_len, pred_len, channels, d_model, dropout):
        super().__init__()
        self.time_embedding = nn.Linear(seq_len, d_model)
        self.token_embedding = nn.Parameter(torch.empty(channels, d_model))
        nn.init.normal_(self.token_embedding, std=0.02)
        self.encoder = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.decoder = nn.Linear(d_model, pred_len)
        # Default for amplitude changes; phase heads are initialized below.
        nn.init.zeros_(self.decoder.weight)
        nn.init.zeros_(self.decoder.bias)

    @torch.no_grad()
    def initialize_as_mean(self):
        """Initialize F(x) = mean_t(x) at every horizon, using existing weights.

        Hidden coordinate 0 carries the mean. Its token/bias and nonlinear
        branch start at zero, and every output initially reads this coordinate.
        All weights remain trainable; forward contains no fixed mean shortcut.
        Other hidden coordinates retain their ordinary random initialization.
        """
        self.time_embedding.weight[0].fill_(1.0 / self.time_embedding.in_features)
        self.time_embedding.bias[0].zero_()
        self.token_embedding[:, 0].zero_()
        self.encoder[1].weight[0].zero_()
        self.encoder[1].bias[0].zero_()
        self.decoder.weight.zero_()
        self.decoder.weight[:, 0].fill_(1.0)
        self.decoder.bias.zero_()

    def forward(self, x):
        # x: [B, number of modes/channels, historical time steps]
        hidden = self.time_embedding(x)
        hidden = hidden + self.token_embedding[:x.size(1)].unsqueeze(0)
        return self.decoder(hidden + self.encoder(hidden))


class Model(nn.Module):
    """Learnable spectral selection with the original direct forecasting heads.

    `rank` / `selected_rank` retain the INITIAL integer rank as a calibration
    marker only. `learnable_rank` is the optimized continuous rank budget;
    `mode_weights().sum()` is the effective soft rank used by the forecast.
    """

    def __init__(self, configs):
        super().__init__()
        self.task_name = getattr(configs, "task_name", "long_term_forecast")
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.enc_in = configs.enc_in
        initial_energy = float(getattr(configs, "phase_energy", 0.7))
        if not 0 < initial_energy < 1:
            raise ValueError("Learnable phase_energy initialization must be in (0, 1)")
        self.energy_logit = nn.Parameter(torch.tensor(math.log(initial_energy / (1 - initial_energy))))
        self.rank_logit = nn.Parameter(torch.tensor(0.0))
        self.energy_temperature = float(getattr(configs, "phase_energy_temperature", 0.05))
        self.rank_temperature = float(getattr(configs, "phase_rank_temperature", 1.0))
        self.initial_rank = float(getattr(configs, "phase_rank_init", 0.0))
        if not all(math.isfinite(v) and v > 0 for v in
                   (self.energy_temperature, self.rank_temperature)):
            raise ValueError("Selection temperatures must be finite and positive")
        if not math.isfinite(self.initial_rank) or not 0 <= self.initial_rank <= self.enc_in:
            raise ValueError("phase_rank_init must be 0 (automatic) or in (0, enc_in]")
        self.eps = 1e-5
        if self.task_name not in ("long_term_forecast", "short_term_forecast"):
            raise ValueError("HilbertSVDDirectLearnable only supports forecasting tasks")
        if self.seq_len < 3 or self.pred_len < 1 or self.enc_in < 1:
            raise ValueError("Require seq_len >= 3, pred_len >= 1, enc_in >= 1")
        d_model = getattr(configs, "d_model", 64)
        dropout = getattr(configs, "dropout", 0.1)
        self.shared_predictor = TemporalMLP(
            self.seq_len - 1, self.pred_len, self.enc_in, d_model, dropout)
        self.residual_predictor = TemporalMLP(
            self.seq_len - 1, self.pred_len, self.enc_in, d_model, dropout)
        # Direct absolute predictions need a nonzero, input-dependent start.
        self.shared_predictor.initialize_as_mean()
        self.residual_predictor.initialize_as_mean()
        self.amplitude_predictor = TemporalMLP(
            self.seq_len, self.pred_len, self.enc_in, d_model, dropout)
        # Decode the entire future trajectory from history and predicted
        # phase/amplitude features. Phase sin/cos are inputs, not a fixed
        # signal reconstruction formula. A temporal MLP avoids expanding
        # [B, C, H, d_model], which is costly for large multivariate datasets.
        self.signal_decoder = TemporalMLP(
            self.seq_len + 4 * self.pred_len, self.pred_len,
            self.enc_in, d_model, dropout)
        # Let the reconstruction loss reach the phase branches from step one.
        nn.init.normal_(self.signal_decoder.decoder.weight, std=0.01)

        # Equalize feature-block length contributions to the first decoder
        # projection. This does NOT normalize away amplitude/phase values.
        # At H=L all factors are one; total squared scale remains L+4H.
        feature_scale = torch.ones(self.seq_len + 4 * self.pred_len)
        block_budget = feature_scale.numel() / 5.0
        feature_scale[:self.seq_len] = math.sqrt(block_budget / self.seq_len)
        feature_scale[self.seq_len:] = math.sqrt(block_budget / self.pred_len)
        self.register_buffer('decoder_feature_scale', feature_scale)

        # alpha(h) = sigmoid(bias - softplus(decay) * h / seq_len).
        # Blend predicted increments with the constant-speed prior.
        self.gate_bias = nn.Parameter(torch.tensor(2.0))
        self.gate_decay = nn.Parameter(torch.tensor(0.0))
        self.register_buffer("horizon", torch.arange(1, self.pred_len + 1).float())
        self.register_buffer("energy_midpoints", torch.zeros(self.enc_in))
        self.register_buffer("mode_positions", torch.arange(self.enc_in).float() + 0.5)
        self.register_buffer("available_modes", torch.zeros(self.enc_in))
        # Full basis is retained so training can add or remove modes.
        self.register_buffer("shared_basis", torch.zeros(self.enc_in, self.enc_in))
        self.register_buffer("selected_rank", torch.tensor(0, dtype=torch.long))
        self.register_buffer("singular_values", torch.zeros(self.enc_in))
        self.register_buffer("captured_energy", torch.tensor(0.0))
        self.register_buffer("basis_window_count", torch.tensor(0, dtype=torch.long))
        self.register_buffer("basis_phase_mean", torch.zeros(self.enc_in, 1))

    @property
    def rank(self):
        return int(self.selected_rank.item())

    def _check_input(self, x):
        if x.ndim != 3 or tuple(x.shape[1:]) != (self.seq_len, self.enc_in):
            raise ValueError(
                "Expected [B, {}, {}], got {}".format(
                    self.seq_len, self.enc_in, tuple(x.shape)))
        if x.size(0) == 0 or not x.is_floating_point() or x.is_complex():
            raise ValueError("Input must be a nonempty real floating-point batch")

    def _phase_features(self, x):
        self._check_input(x)
        x = x.float()
        mean = x.mean(dim=1, keepdim=True).detach()
        scale = torch.sqrt(x.var(dim=1, keepdim=True, unbiased=False) + self.eps).detach()
        normalized = ((x - mean) / scale).transpose(1, 2)
        analytic = analytic_signal(normalized)
        amplitude = analytic.abs()
        # Phase is undefined at zero amplitude; choose zero there explicitly.
        safe_analytic = torch.where(amplitude > self.eps, analytic, torch.ones_like(analytic))
        phase = torch.angle(safe_analytic)
        raw_delta = phase[..., 1:] - phase[..., :-1]
        delta = torch.remainder(raw_delta + math.pi, 2 * math.pi) - math.pi
        delta = torch.where((delta == -math.pi) & (raw_delta > 0), -delta, delta)
        # These wrapped differences equal differences of unwrapped phase.
        unwrapped = torch.cat([
            phase[..., :1], phase[..., :1] + delta.cumsum(dim=-1)
        ], dim=-1)
        return amplitude, unwrapped, delta, mean, scale

    @torch.no_grad()
    def _initialize_from_delta(self, delta):
        if self.rank:
            return self.rank
        # Center each channel across ALL concatenated training columns, not
        # across channels and not independently within each window/batch.
        matrix = delta.detach().permute(1, 0, 2).reshape(self.enc_in, -1).to(
            device='cpu', dtype=torch.float64)
        if not torch.isfinite(matrix).all():
            raise ValueError('Nonfinite phase increments in training histories')
        phase_mean = matrix.mean(dim=1, keepdim=True)
        with torch.autocast(device_type='cpu', enabled=False):
            u, singular_values, _ = torch.linalg.svd(matrix - phase_mean, full_matrices=False)
        return self._store_basis(u, singular_values, delta.size(0), phase_mean)

    @torch.no_grad()
    def _store_basis(self, u, singular_values, window_count, phase_mean):
        energy = singular_values.double().square()
        total = energy.sum()
        if total.item() == 0:
            rank, captured = 1, 1.0  # The centered calibration matrix is zero.
        else:
            cumulative = energy.cumsum(dim=0) / total
            # Calibration runs on CPU float64 even when the model is on CUDA.
            # Copy only this no-grad initialization value; mode_weights() keeps
            # using the trainable threshold on the model device during training.
            threshold = self.energy_threshold.to(device=cumulative.device, dtype=cumulative.dtype)
            rank = min(int((cumulative < threshold).sum().item()) + 1,
                       singular_values.numel())
            captured = cumulative[rank - 1].item()
        count = singular_values.numel()
        self.shared_basis.zero_()
        self.shared_basis[:, :count].copy_(u[:, :count])
        fractions = energy / total if total.item() > 0 else torch.ones_like(energy) / count
        self.energy_midpoints.fill_(1.0)
        self.energy_midpoints[:count].copy_(fractions.cumsum(0) - 0.5 * fractions)
        self.available_modes.zero_()
        self.available_modes[:count].fill_(1.0)
        initial_rank = self.initial_rank or rank
        ratio = min(max(initial_rank / self.enc_in, 0.01), 0.99)
        self.rank_logit.fill_(math.log(ratio / (1 - ratio)))
        self.singular_values.zero_()
        self.singular_values[:singular_values.numel()].copy_(singular_values)
        self.captured_energy.fill_(captured)
        self.selected_rank.fill_(rank)
        self.basis_window_count.fill_(window_count)
        self.basis_phase_mean.copy_(phase_mean)
        return rank

    @torch.no_grad()
    def initialize_basis(self, training_histories):
        """Fit once on ALL [N, seq_len, enc_in] TRAIN histories.

        Later calls are no-ops. Call before wrapping in DataParallel/DDP.
        For datasets that do not fit in memory, use initialize_basis_from_batches.
        """
        if self.rank:
            return self.rank
        return self._initialize_from_delta(self._phase_features(training_histories)[2])

    @torch.no_grad()
    def initialize_basis_from_batches(self, training_batches):
        """Fit the concatenated matrix of ALL windows without storing its columns.

        D_centered = D_all - mean_columns(D_all). Accumulate its centered
        scatter with stable batch-mean merging, including the between-batch
        mean term. Its eigenvectors/squared singular values give the SVD of
        the globally centered matrix. No sampling or intermediate rank
        truncation occurs. CPU float64 avoids subtracting two large raw
        second moments. Only the final basis/statistics are saved.
        """
        if self.rank:
            return self.rank
        scatter = torch.zeros(self.enc_in, self.enc_in, dtype=torch.float64, device='cpu')
        phase_mean = torch.zeros(self.enc_in, 1, dtype=torch.float64, device='cpu')
        column_count = 0
        window_count = 0
        for histories in training_batches:
            histories = histories.to(device=self.shared_basis.device, dtype=torch.float32)
            delta = self._phase_features(histories)[2]
            matrix = delta.permute(1, 0, 2).reshape(self.enc_in, -1).to(
                device='cpu', dtype=torch.float64)
            if not torch.isfinite(matrix).all():
                raise ValueError('Nonfinite phase increments in training histories')
            with torch.autocast(device_type='cpu', enabled=False):
                batch_columns = matrix.size(1)
                batch_mean = matrix.mean(dim=1, keepdim=True)
                centered = matrix - batch_mean
                scatter.addmm_(centered, centered.T)
                total_columns = column_count + batch_columns
                mean_difference = batch_mean - phase_mean
                if column_count:
                    scatter.addmm_(mean_difference, mean_difference.T,
                                   alpha=column_count * batch_columns / total_columns)
                phase_mean.add_(mean_difference, alpha=batch_columns / total_columns)
                column_count = total_columns
            window_count += histories.size(0)
        if window_count == 0:
            raise ValueError('No training windows supplied for HilbertSVDDirect initialization')
        with torch.autocast(device_type='cpu', enabled=False):
            eigenvalues, eigenvectors = torch.linalg.eigh(scatter)
            # Roundoff can produce tiny negative eigenvalues for a PSD matrix.
            singular_values = eigenvalues.flip(0).clamp_min(0).sqrt()
        return self._store_basis(eigenvectors.flip(1), singular_values, window_count, phase_mean)

    @property
    def energy_threshold(self):
        return self.energy_logit.sigmoid()

    @property
    def learnable_rank(self):
        # (0, C) allows the one-channel US_Birth dataset to learn attenuation.
        return self.enc_in * self.rank_logit.sigmoid()

    def mode_weights(self):
        energy_mask = torch.sigmoid(
            (self.energy_threshold - self.energy_midpoints) / self.energy_temperature)
        rank_mask = torch.sigmoid(
            (self.learnable_rank - self.mode_positions) / self.rank_temperature)
        return energy_mask * rank_mask * self.available_modes

    def weighted_basis(self):
        # Clamping only guards sqrt backward at numerical underflow.
        return self.shared_basis * self.mode_weights().clamp_min(1e-12).sqrt().unsqueeze(0)

    @torch.no_grad()
    def selection_statistics(self):
        weights = self.mode_weights()
        energy = self.singular_values.square()
        total = energy.sum()
        return dict(energy_threshold=float(self.energy_threshold),
                    rank_parameter=float(self.learnable_rank),
                    effective_rank=float(weights.sum()),
                    modes_above_half=int((weights >= 0.5).sum()),
                    initial_hard_rank=self.rank,
                    weighted_energy=float((weights * energy).sum() / total) if total > 0 else 0.0)

    def decompose(self, delta):
        """D = B G + E exactly; soft selection does not imply B.T E = 0."""
        if not self.rank:
            raise RuntimeError("Call initialize_basis(training_histories) first")
        basis = self.weighted_basis()
        coefficients = torch.matmul(basis.T, delta)
        residual = delta - torch.matmul(basis, coefficients)
        return coefficients, residual

    def horizon_gate(self):
        """Direct prediction weight alpha(h), shape [1, 1, H]."""
        logits = self.gate_bias - F.softplus(self.gate_decay) * self.horizon / self.seq_len
        return logits.sigmoid().reshape(1, 1, self.pred_len)

    def integrate_phase(self, learned_delta, prior, last_phase):
        """Blend absolute increments with the mean prior, then accumulate."""
        gate = self.horizon_gate()
        future_delta = gate * learned_delta + (1 - gate) * prior
        return future_delta, last_phase + future_delta.cumsum(dim=-1), gate

    def forecast(self, x_enc, x_mark_enc=None, x_dec=None, x_mark_dec=None,
                 return_components=False):
        amplitude, phase, delta, mean, scale = self._phase_features(x_enc)
        if not self.rank:
            raise RuntimeError(
                "HilbertSVDDirectLearnable is not calibrated. Load a trained state_dict or initialize "
                "the basis from ALL training histories before training/evaluation.")

        # All phase projections and accumulation stay in float32 under AMP.
        with torch.autocast(device_type=x_enc.device.type, enabled=False):
            coefficients, residual = self.decompose(delta)
        g_future = self.shared_predictor(coefficients)
        e_raw_future = self.residual_predictor(residual)

        with torch.autocast(device_type=x_enc.device.type, enabled=False):
            basis = self.weighted_basis()
            g_future = g_future.float()
            e_raw_future = e_raw_future.float()
            shared_future = torch.matmul(basis, g_future)
            residual_future = e_raw_future - torch.matmul(
                basis, torch.matmul(basis.T, e_raw_future))
            learned_delta = shared_future + residual_future
            prior = delta.mean(dim=-1, keepdim=True)
            future_delta, future_phase, gate = self.integrate_phase(
                learned_delta, prior, phase[..., -1:])

        log_amplitude = amplitude.clamp_min(self.eps).log()
        log_future = log_amplitude[..., -1:] + self.amplitude_predictor(log_amplitude)
        log_future = log_future.float().clamp(-12, 12)
        future_amplitude = log_future.exp()
        normalized_history = ((x_enc.float() - mean) / scale).transpose(1, 2)
        decoder_input = torch.cat([
            normalized_history, log_future, future_phase.sin(),
            future_phase.cos(), future_delta,
        ], dim=-1) * self.decoder_feature_scale
        normalized_future = self.signal_decoder(decoder_input).float()
        # Constant histories have no oscillation to extrapolate.
        active = amplitude.amax(dim=-1, keepdim=True) > self.eps
        future_amplitude = future_amplitude * active
        normalized_future = normalized_future * active
        prediction = normalized_future.transpose(1, 2) * scale + mean

        if return_components:
            return prediction, {
                "delta": delta, "coefficients": coefficients, "residual": residual,
                "shared_delta": shared_future, "residual_delta": residual_future,
                "g_future": g_future, "e_raw_future": e_raw_future,
                "e_future": residual_future, "learned_delta": learned_delta,
                "prior_delta": prior, "gate": gate, "future_delta": future_delta,
                "future_phase": future_phase, "future_amplitude": future_amplitude,
                "mode_weights": self.mode_weights(),
                "decoder_input": decoder_input, "normalized_prediction": normalized_future,
            }
        return prediction

    def forward(self, x_enc, x_mark_enc=None, x_dec=None, x_mark_dec=None, mask=None):
        # Direct horizon decoder; calendar marks and decoder values are unused.
        return self.forecast(x_enc, x_mark_enc, x_dec, x_mark_dec)
