import types

import torch
import torch.nn as nn

from layers.RevIN import RevIN


def _cfg(configs):
    """Fill in the fields the official implementations read, with TSLib's own defaults."""
    c = types.SimpleNamespace(**vars(configs))
    c.task_name = 'long_term_forecast'
    c.dec_in = c.enc_in
    c.c_out = c.enc_in
    c.d_layers = getattr(c, 'd_layers', getattr(c, 'e_layers', 1)) or 1
    c.factor = getattr(c, 'factor', 1) or 1
    c.distil = getattr(c, 'distil', True)
    c.embed = getattr(c, 'embed', 'timeF') or 'timeF'
    c.freq = getattr(c, 'freq', 'h') or 'h'
    c.activation = getattr(c, 'activation', 'gelu') or 'gelu'
    c.output_attention = False
    c.moving_avg = getattr(c, 'moving_avg', 25) or 25
    c.num_class = 1
    if getattr(c, 'dropout', None) is None:
        c.dropout = 0.1
    return c


class _Wrapper(nn.Module):
    """Per-window instance normalization around a TSLib forecaster, plus the decoder inputs it expects."""

    def __init__(self, configs, factory):
        super().__init__()
        self.cfg = _cfg(configs)
        self.net = factory(self.cfg)
        self.C = self.cfg.enc_in
        self.pred_len = self.cfg.pred_len
        self.label_len = self.cfg.label_len
        self.revin = RevIN(self.C, affine=True)
        self.use_norm = getattr(configs, 'use_norm', 1)

    def forward(self, x_enc, x_mark_enc=None, x_dec=None, x_mark_dec=None, *a, **k):
        if self.use_norm:
            x_enc = self.revin(x_enc, 'norm')
        B, L, C = x_enc.shape
        dec = torch.zeros(B, self.label_len + self.pred_len, C, device=x_enc.device, dtype=x_enc.dtype)
        dec[:, :self.label_len] = x_enc[:, -self.label_len:]
        if x_mark_enc is not None:
            m = x_mark_enc.shape[-1]
            dm = torch.zeros(B, self.label_len + self.pred_len, m, device=x_enc.device, dtype=x_enc.dtype)
            dm[:, :self.label_len] = x_mark_enc[:, -self.label_len:]
        else:
            dm = None
        out = self.net(x_enc, x_mark_enc, dec, dm)
        if isinstance(out, tuple):
            out = out[0]
        return self.revin(out, 'denorm') if self.use_norm else out
