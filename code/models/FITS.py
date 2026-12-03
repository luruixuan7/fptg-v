import torch
import torch.nn as nn

class Model(nn.Module):
    """FITS: Frequency Interpolation Time Series Forecasting (fixed cut_freq default)"""
    def __init__(self, configs):
        super(Model, self).__init__()
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.individual = getattr(configs, 'individual', False)
        self.channels = configs.enc_in

        # Official default: seq_len // base_T + 1 * H_order + 10
        base_T = getattr(configs, 'base_T', 24)
        H_order = getattr(configs, 'H_order', 2)
        self.dominance_freq = getattr(configs, 'cut_freq', 0)
        if self.dominance_freq == 0:
            self.dominance_freq = int(self.seq_len // base_T + 1) * H_order + 10

        self.length_ratio = (self.seq_len + self.pred_len) / self.seq_len

        if self.individual:
            self.freq_upsampler = nn.ModuleList()
            for i in range(self.channels):
                self.freq_upsampler.append(
                    nn.Linear(self.dominance_freq, int(self.dominance_freq * self.length_ratio)).to(torch.cfloat)
                )
        else:
            self.freq_upsampler = nn.Linear(
                self.dominance_freq, int(self.dominance_freq * self.length_ratio)
            ).to(torch.cfloat)

    def forward(self, x, x_mark_enc=None, x_dec=None, x_mark_dec=None, mask=None):
        # RIN normalization
        x_mean = torch.mean(x, dim=1, keepdim=True)
        x = x - x_mean
        x_var = torch.var(x, dim=1, keepdim=True) + 1e-5
        x = x / torch.sqrt(x_var)

        # Low-pass filter
        low_specx = torch.fft.rfft(x, dim=1)
        low_specx[:, self.dominance_freq:] = 0
        low_specx = low_specx[:, 0:self.dominance_freq, :]

        # Frequency interpolation
        if self.individual:
            low_specxy_ = torch.zeros(
                [low_specx.size(0), int(self.dominance_freq * self.length_ratio), low_specx.size(2)],
                dtype=low_specx.dtype
            ).to(low_specx.device)
            for i in range(self.channels):
                low_specxy_[:, :, i] = self.freq_upsampler[i](low_specx[:, :, i].permute(0, 1)).permute(0, 1)
        else:
            low_specxy_ = self.freq_upsampler(low_specx.permute(0, 2, 1)).permute(0, 2, 1)

        # Zero padding to target size + inverse FFT
        target_bins = int((self.seq_len + self.pred_len) / 2 + 1)
        upsampled_bins = low_specxy_.size(1)
        # Clamp to avoid size mismatch
        actual_bins = min(upsampled_bins, target_bins)

        low_specxy = torch.zeros(
            [low_specxy_.size(0), target_bins, low_specxy_.size(2)],
            dtype=low_specxy_.dtype
        ).to(low_specxy_.device)
        low_specxy[:, 0:actual_bins, :] = low_specxy_[:, 0:actual_bins, :]
        low_xy = torch.fft.irfft(low_specxy, dim=1)
        low_xy = low_xy * self.length_ratio

        # Reverse RIN
        xy = low_xy * torch.sqrt(x_var) + x_mean
        return xy
