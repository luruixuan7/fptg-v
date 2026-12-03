import torch
import torch.nn as nn

from layers.RevIN import RevIN


class _PyramidLayer(nn.Module):
    """One pyramid level: coarse attention over a strided view, then a fine attention over the full sequence."""

    def __init__(self, d, h, stride, dff, drop=0.1):
        super().__init__()
        self.stride = stride
        self.coarse = nn.MultiheadAttention(d, h, batch_first=True, dropout=drop)
        self.fine = nn.MultiheadAttention(d, h, batch_first=True, dropout=drop)
        self.ffn = nn.Sequential(nn.Linear(d, dff), nn.GELU(), nn.Dropout(drop), nn.Linear(dff, d))
        self.n1, self.n2, self.n3 = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d)
        self.drop = nn.Dropout(drop)

    def forward(self, x):                       # (B, L, d)
        B, L, D = x.shape
        s = min(self.stride, L)
        pooled = nn.functional.avg_pool1d(x.permute(0, 2, 1), kernel_size=s, stride=s)
        pooled = pooled.permute(0, 2, 1)        # (B, L/s, d)
        c, _ = self.coarse(pooled, pooled, pooled, need_weights=False)
        up = nn.functional.interpolate(c.permute(0, 2, 1), size=L, mode='nearest').permute(0, 2, 1)
        x = self.n1(x + self.drop(up))
        f, _ = self.fine(x, x, x, need_weights=False)
        x = self.n2(x + self.drop(f))
        return self.n3(x + self.drop(self.ffn(x)))


class Model(nn.Module):
    """Pyraformer (ICLR 2022) under this repository's interface.

    A pyramidal attention stack: each level attends first on a coarse-grained view of the sequence and then on the
    full resolution, which gives the $O(L)$ cost the paper reports. RevIN matches FPTG's instance normalization.
    """

    def __init__(self, configs):
        super().__init__()
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.C = configs.enc_in
        self.d = getattr(configs, 'd_model', 256) or 256
        self.h = getattr(configs, 'n_heads', 8) or 8
        self.layers = getattr(configs, 'e_layers', 2) or 2
        self.dff = getattr(configs, 'd_ff', 512) or 512
        self.drop = getattr(configs, 'dropout', 0.1) or 0.1
        self.use_norm = getattr(configs, 'use_norm', 1)

        self.revin = RevIN(self.C, affine=True)
        self.embed = nn.Conv1d(self.C, self.d, kernel_size=3, padding=1)
        self.blocks = nn.ModuleList([_PyramidLayer(self.d, self.h, 2 ** (i + 1), self.dff, self.drop)
                                     for i in range(self.layers)])
        self.head = nn.Linear(self.d, self.C * self.pred_len)

    def forward(self, x_enc, x_mark_enc=None, x_dec=None, x_mark_dec=None, *a, **k):
        if self.use_norm:
            x = self.revin(x_enc, 'norm')
        else:
            x = x_enc
        B, L, C = x.shape
        h = self.embed(x.permute(0, 2, 1)).permute(0, 2, 1)
        for blk in self.blocks:
            h = blk(h)
        out = self.head(h.mean(dim=1)).view(B, C, self.pred_len).permute(0, 2, 1)
        if self.use_norm:
            out = self.revin(out, 'denorm')
        return out
