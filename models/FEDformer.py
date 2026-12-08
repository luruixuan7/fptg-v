import torch
import torch.nn as nn
import torch.fft

from layers.RevIN import RevIN


class _FourierBlock(nn.Module):
    """FEDformer's Fourier block: random mode selection, low-rank complex multiplication, inverse transform."""

    def __init__(self, L, d, modes=32, dropout=0.1):
        super().__init__()
        self.L = L
        self.modes = modes
        self.d = d
        m = modes
        scale = 1.0 / (d * d)
        self.w1 = nn.Parameter(scale * torch.randn(d, d, m, dtype=torch.cfloat))
        self.w2 = nn.Parameter(scale * torch.randn(d, d, m, dtype=torch.cfloat))
        self.drop = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(d)

    def forward(self, x):                    # (B, L, d)
        B, L, D = x.shape
        xf = torch.fft.rfft(x, dim=1)        # (B, L//2+1, d)
        n = xf.shape[1]
        m = min(self.modes, n)
        idx = torch.randperm(n, device=x.device)[:m]
        xf = xf[:, idx, :]
        out = torch.zeros_like(xf)
        for i in range(m):
            out[:, i, :] = torch.einsum('bd,de->be', xf[:, i, :], self.w1[:, :, i]) * \
                           torch.einsum('bd,de->be', xf[:, i, :], self.w2[:, :, i])
        full = torch.zeros(B, n, D, dtype=xf.dtype, device=x.device)
        full[:, idx, :] = out
        y = torch.fft.irfft(full, n=L, dim=1)
        return self.norm(x + self.drop(y))


class Model(nn.Module):
    """FEDformer (ICML 2022) under this repository's interface.

    Frequency-enhanced blocks with random mode selection, stacked over the lookback, followed by a linear head. RevIN
    matches FPTG's instance normalization.
    """

    def __init__(self, configs):
        super().__init__()
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.C = configs.enc_in
        self.d = getattr(configs, 'd_model', 256) or 256
        self.layers = getattr(configs, 'e_layers', 2) or 2
        self.drop = getattr(configs, 'dropout', 0.1) or 0.1
        self.use_norm = getattr(configs, 'use_norm', 1)
        self.modes = getattr(configs, 'modes', 32) or 32

        self.revin = RevIN(self.C, affine=True)
        self.embed = nn.Linear(self.C, self.d)
        self.blocks = nn.ModuleList([_FourierBlock(self.seq_len, self.d, self.modes, self.drop)
                                     for _ in range(self.layers)])
        self.head = nn.Linear(self.d, self.C * self.pred_len)

    def forward(self, x_enc, x_mark_enc=None, x_dec=None, x_mark_dec=None, *a, **k):
        if self.use_norm:
            x = self.revin(x_enc, 'norm')
        else:
            x = x_enc
        B, L, C = x.shape
        h = self.embed(x)                        # (B, L, d)
        for blk in self.blocks:
            h = blk(h)
        out = self.head(h[:, -1, :]).view(B, C, self.pred_len)
        out = out.permute(0, 2, 1)
        if self.use_norm:
            out = self.revin(out, 'denorm')
        return out
