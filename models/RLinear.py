import torch
import torch.nn as nn
from layers.RevIN import RevIN

class Model(nn.Module):
    """RLinear: RevIN + Linear projection (batched, not per-channel loop)"""
    def __init__(self, configs):
        super(Model, self).__init__()
        self.pred_len = configs.pred_len
        self.enc_in = configs.enc_in
        self.individual = getattr(configs, 'individual', False)
        self.rev = getattr(configs, 'rev', True)
        if self.individual:
            self.Linear = nn.ModuleList([
                nn.Linear(configs.seq_len, configs.pred_len) for _ in range(configs.enc_in)
            ])
        else:
            self.Linear = nn.Linear(configs.seq_len, configs.pred_len)
        self.dropout = nn.Dropout(0.1)
        self.rev_layer = RevIN(configs.enc_in) if self.rev else None

    def forward(self, x, x_mark_enc=None, x_dec=None, x_mark_dec=None, mask=None):
        x = self.rev_layer(x, 'norm') if self.rev_layer else x
        x = self.dropout(x)
        if self.individual:
            pred = torch.zeros([x.size(0), self.pred_len, x.size(2)], dtype=x.dtype).to(x.device)
            for idx, proj in enumerate(self.Linear):
                pred[:, :, idx] = proj(x[:, :, idx])
        else:
            pred = self.Linear(x.transpose(1, 2)).transpose(1, 2)
        pred = self.rev_layer(pred, 'denorm') if self.rev_layer else pred
        return pred
