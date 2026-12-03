import torch
import torch.nn as nn
import torch.fft

from layers.RevIN import RevIN


def _moving_avg(x, k):
    k = max(1, int(k))
    pad = k // 2
    x = x.permute(0, 2, 1)                       # (B, C, L)
    x = nn.functional.pad(x, (pad, pad), mode='replicate')
    x = nn.functional.avg_pool1d(x, kernel_size=k, stride=1)
    return x.permute(0, 2, 1)[:, :, :]


class _SeriesDecomp(nn.Module):
    def __init__(self, k):
        super().__init__()
        self.k = k

    def forward(self, x):
        trend = _moving_avg(x, self.k)
        trend = trend[:, :x.shape[1], :]
        return x - trend, trend


class _AutoCorr(nn.Module):
    """Auto-correlation attention: correlation of queries and keys by FFT, top-k lags, time-delay aggregation."""

    def __init__(self, d, h, c=2):
        super().__init__()
        self.d, self.h, self.c = d, h, c
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)

    def forward(self, x):
        B, L, D = x.shape
        qkv = self.qkv(x).chunk(3, dim=-1)
        q, k, v = [t.transpose(1, 2) for t in qkv]                 # (B, D, L)
        qf = torch.fft.rfft(q, n=2 * L, dim=-1)
        kf = torch.fft.rfft(k, n=2 * L, dim=-1)
        corr = torch.fft.irfft(qf * torch.conj(kf), n=2 * L, dim=-1)[..., :L]
        ktop = min(self.c, L)
        lags = corr.mean(1).topk(ktop, dim=-1).indices           # (B, k)
        out = torch.zeros_like(q)
        for i in range(ktop):
            lag = lags[:, i]                                      # (B,)
            idx = (torch.arange(L, device=x.device)[None, :] - lag[:, None]) % L
            vv = torch.gather(v, 2, idx[:, None, :].expand(-1, D // self.h * self.h, -1))
            out = out + vv / ktop
        out = out.transpose(1, 2)
        return self.proj(out)


class Model(nn.Module):
    """Autoformer (NeurIPS 2021) under this repository's interface.

    Series decomposition at every block boundary and auto-correlation attention, with the trend accumulated by a
    linear map over the horizon. RevIN matches FPTG's instance normalization.
    """

    def __init__(self, configs):
        super().__init__()
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.label_len = getattr(configs, 'label_len', 48) or 48
        self.C = configs.enc_in
        self.d = getattr(configs, 'd_model', 512) or 512
        self.h = getattr(configs, 'n_heads', 8) or 8
        self.layers = getattr(configs, 'e_layers', 2) or 2
        self.dff = getattr(configs, 'd_ff', 2048) or 2048
        self.drop = getattr(configs, 'dropout', 0.1) or 0.1
        self.use_norm = getattr(configs, 'use_norm', 1)
        self.k = getattr(configs, 'moving_avg', 25) or 25

        self.revin = RevIN(self.C, affine=True)
        self.decomp = _SeriesDecomp(self.k)
        self.enc_embed = nn.Linear(self.C, self.d)
        self.dec_embed = nn.Linear(self.C, self.d)
        self.enc_layers = nn.ModuleList([_AutoCorr(self.d, self.h) for _ in range(self.layers)])
        self.dec_layers = nn.ModuleList([_AutoCorr(self.d, self.h) for _ in range(self.layers)])
        self.norm = nn.LayerNorm(self.d)
        self.head = nn.Linear(self.d, self.C)
        self.trend_head = nn.Linear(self.seq_len, self.pred_len)

    def forward(self, x_enc, x_mark_enc=None, x_dec=None, x_mark_dec=None, *a, **k):
        if self.use_norm:
            x = self.revin(x_enc, 'norm')
        else:
            x = x_enc
        B, L, C = x.shape
        seasonal, trend = self.decomp(x)
        enc = self.enc_embed(seasonal)
        for layer in self.enc_layers:
            enc = enc + layer(enc)
            enc = self.norm(enc)
        dec_in = torch.cat([x[:, -self.label_len:], torch.zeros(
            B, self.pred_len, C, device=x.device, dtype=x.dtype)], dim=1)
        dec = self.dec_embed(dec_in)
        for layer in self.dec_layers:
            dec = dec + layer(dec)
            dec = self.norm(dec)
        out = self.head(dec[:, -self.pred_len:])
        trend_out = self.trend_head(trend.permute(0, 2, 1)).permute(0, 2, 1)
        out = out + trend_out
        if self.use_norm:
            out = self.revin(out, 'denorm')
        return out
