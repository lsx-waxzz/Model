"""Shared analytic signal, temporal heads and phase extraction."""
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


class PhaseFeatures:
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
