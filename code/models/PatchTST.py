import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from layers.RevIN import RevIN


class Model(nn.Module):
    """PatchTST (ICLR 2023) under this repository's interface.

    Channel-independent patching: every variate is split into overlapping patches, the patches are embedded, run
    through a transformer encoder and flattened into the horizon. RevIN gives the same instance normalization as
    FPTG.

    Speed and memory: all variates of a batch are processed in one chunk when they fit, with per-layer gradient
    checkpointing, which keeps the number of kernel launches small; if the GPU runs out of memory the forward retries
    with a smaller chunk. Chunking does not change the result, because the model is channel independent.
    """

    def __init__(self, configs):
        super().__init__()
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.C = configs.enc_in
        self.patch_len = getattr(configs, 'patch_len', 16) or 16
        self.stride = getattr(configs, 'stride', 8) or 8
        self.d_model = getattr(configs, 'd_model', 128) or 128
        self.n_heads = getattr(configs, 'n_heads', 8) or 8
        self.e_layers = getattr(configs, 'e_layers', 3) or 3
        self.d_ff = getattr(configs, 'd_ff', 256) or 256
        self.dropout = getattr(configs, 'dropout', 0.1) or 0.1
        self.use_norm = getattr(configs, 'use_norm', 1)
        self.chunk = int(getattr(configs, 'chunk', 2048) or 2048)

        self.revin = RevIN(self.C, affine=True)
        self.n_patch = (self.seq_len - self.patch_len) // self.stride + 1
        self.patch_embed = nn.Linear(self.patch_len, self.d_model)
        self.pos = nn.Parameter(torch.zeros(1, self.n_patch, self.d_model))
        nn.init.trunc_normal_(self.pos, std=0.02)
        self.drop = nn.Dropout(self.dropout)
        layer = nn.TransformerEncoderLayer(
            d_model=self.d_model, nhead=self.n_heads, dim_feedforward=self.d_ff,
            dropout=self.dropout, activation='gelu', batch_first=True)
        self.layers = nn.ModuleList([layer for _ in range(self.e_layers)])
        self.norm = nn.LayerNorm(self.d_model)
        self.flatten = nn.Flatten(start_dim=1)
        self.head = nn.Linear(self.n_patch * self.d_model, self.pred_len)

    def _encode(self, h):
        B, L = h.shape
        h = h.unsqueeze(1).unfold(dimension=2, size=self.patch_len, step=self.stride).squeeze(1)
        h = self.patch_embed(h) + self.pos
        h = self.drop(h)
        for layer in self.layers:
            h = checkpoint(layer, h, use_reentrant=False) if self.training else layer(h)
        return self.head(self.flatten(self.norm(h)))

    def _run(self, h):
        outs = [self._encode(h[i:i + self.chunk]) for i in range(0, h.shape[0], self.chunk)]
        return torch.cat(outs, dim=0)

    def forward(self, x_enc, x_mark_enc=None, x_dec=None, x_mark_dec=None, *a, **k):
        x = self.revin(x_enc, 'norm') if self.use_norm else x_enc
        B, L, C = x.shape
        h = x.permute(0, 2, 1).reshape(B * C, L)
        try:
            flat = self._run(h)
        except RuntimeError as exc:
            if 'out of memory' not in str(exc).lower():
                raise
            torch.cuda.empty_cache()
            self.chunk = max(128, min(self.chunk, h.shape[0]) // 2)
            flat = self._run(h)
        out = flat.view(B, C, self.pred_len).permute(0, 2, 1)
        return self.revin(out, 'denorm') if self.use_norm else out
