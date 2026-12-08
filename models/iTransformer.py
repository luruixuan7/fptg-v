import torch
import torch.nn as nn

from layers.RevIN import RevIN


class Model(nn.Module):
    """iTransformer (ICLR 2024) under this repository's interface.

    Inverted attention: every variate is embedded into one token by a linear map over the lookback, self-attention
    runs across variates, and a linear head maps each token to the prediction length. Instance normalization is the
    same RevIN used by FPTG, so the protocol matches the rest of the paper.
    """

    def __init__(self, configs):
        super().__init__()
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.C = configs.enc_in
        self.d_model = getattr(configs, 'd_model', 128) or 128
        self.n_heads = getattr(configs, 'n_heads', 8) or 8
        self.e_layers = getattr(configs, 'e_layers', 2) or 2
        self.d_ff = getattr(configs, 'd_ff', 256) or 256
        self.dropout = getattr(configs, 'dropout', 0.1) or 0.1
        self.use_norm = getattr(configs, 'use_norm', 1)

        self.revin = RevIN(self.C, affine=True)
        self.embed = nn.Linear(self.seq_len, self.d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=self.d_model, nhead=self.n_heads, dim_feedforward=self.d_ff,
            dropout=self.dropout, activation='gelu', batch_first=True, norm_first=False)
        self.encoder = nn.TransformerEncoder(layer, num_layers=self.e_layers)
        self.norm = nn.LayerNorm(self.d_model)
        self.projector = nn.Linear(self.d_model, self.pred_len)

    def forward(self, x_enc, x_mark_enc=None, x_dec=None, x_mark_dec=None, *args, **kwargs):
        if self.use_norm:
            x = self.revin(x_enc, 'norm')
        else:
            x = x_enc
        h = x.transpose(1, 2)                    # (B, C, L)
        h = self.embed(h)                        # (B, C, d)
        h = self.encoder(h)                      # attention across variates
        h = self.norm(h)
        out = self.projector(h)                  # (B, C, T)
        out = out.transpose(1, 2)                # (B, T, C)
        if self.use_norm:
            out = self.revin(out, 'denorm')
        return out
