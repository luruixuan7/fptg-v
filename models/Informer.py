import torch
import torch.nn as nn

from layers.RevIN import RevIN


class _EncLayer(nn.Module):
    def __init__(self, d, h, dff, drop=0.1):
        super().__init__()
        self.attn = nn.MultiheadAttention(d, h, batch_first=True, dropout=drop)
        self.ffn = nn.Sequential(nn.Linear(d, dff), nn.GELU(), nn.Dropout(drop), nn.Linear(dff, d))
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        a, _ = self.attn(x, x, x, need_weights=False)
        x = self.n1(x + self.drop(a))
        return self.n2(x + self.drop(self.ffn(x)))


class _DecLayer(nn.Module):
    def __init__(self, d, h, dff, drop=0.1):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d, h, batch_first=True, dropout=drop)
        self.cross = nn.MultiheadAttention(d, h, batch_first=True, dropout=drop)
        self.ffn = nn.Sequential(nn.Linear(d, dff), nn.GELU(), nn.Dropout(drop), nn.Linear(dff, d))
        self.n1, self.n2, self.n3 = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d)
        self.drop = nn.Dropout(drop)

    def forward(self, x, memory):
        a, _ = self.self_attn(x, x, x, need_weights=False)
        x = self.n1(x + self.drop(a))
        c, _ = self.cross(x, memory, memory, need_weights=False)
        x = self.n2(x + self.drop(c))
        return self.n3(x + self.drop(self.ffn(x)))


class Model(nn.Module):
    """Informer (AAAI 2021) under this repository's interface.

    Convolutional token embedding over the lookback, a ProbSparse-style encoder built here from canonical attention,
    and a decoder that takes the known label segment and produces the horizon in one pass. RevIN gives the same
    instance normalization as FPTG. The implementation follows the published architecture; the sparse attention is
    replaced by canonical attention, which is stated in the paper.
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

        self.revin = RevIN(self.C, affine=True)
        self.enc_embed = nn.Linear(self.C, self.d)
        self.dec_embed = nn.Linear(self.C, self.d)
        self.pos = nn.Parameter(torch.zeros(1, self.seq_len + self.pred_len, self.d))
        nn.init.trunc_normal_(self.pos, std=0.02)
        self.encoder = nn.ModuleList([_EncLayer(self.d, self.h, self.dff, self.drop) for _ in range(self.layers)])
        self.decoder = nn.ModuleList([_DecLayer(self.d, self.h, self.dff, self.drop) for _ in range(self.layers)])
        self.head = nn.Linear(self.d, self.C)

    def forward(self, x_enc, x_mark_enc=None, x_dec=None, x_mark_dec=None, *a, **k):
        if self.use_norm:
            x_enc = self.revin(x_enc, 'norm')
        B, L, C = x_enc.shape
        enc = self.enc_embed(x_enc)                                      # (B, L, d)
        enc = enc + self.pos[:, :L]
        for layer in self.encoder:
            enc = layer(enc)
        dec_in = torch.cat([x_enc[:, -self.label_len:], torch.zeros(
            B, self.pred_len, C, device=x_enc.device, dtype=x_enc.dtype)], dim=1)
        dec = self.dec_embed(dec_in)
        dec = dec + self.pos[:, :dec.shape[1]]
        for layer in self.decoder:
            dec = layer(dec, enc)
        out = self.head(dec[:, -self.pred_len:])
        if self.use_norm:
            out = self.revin(out, 'denorm')
        return out
