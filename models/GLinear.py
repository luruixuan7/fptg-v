import torch
import torch.nn as nn
from layers.RevIN import RevIN

class Model(nn.Module):
    """GLinear: RevIN + Linear(L,L) + GELU + Linear(L,P)"""
    def __init__(self, configs):
        super(Model, self).__init__()
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.in_num_features = configs.enc_in
        self.Linear = nn.Linear(self.seq_len, self.seq_len)
        self.GeLU = nn.GELU()
        self.Hidden1 = nn.Linear(self.seq_len, self.pred_len)
        self.revin_layer = RevIN(self.in_num_features)

    def forward(self, x, x_mark_enc=None, x_dec=None, x_mark_dec=None, mask=None):
        x = self.revin_layer(x, 'norm')
        x3 = x.permute(0, 2, 1)
        x3 = self.Linear(x3)
        x3 = self.GeLU(x3)
        x3 = self.Hidden1(x3)
        x3 = x3.permute(0, 2, 1)
        x3 = self.revin_layer(x3, 'denorm')
        return x3
