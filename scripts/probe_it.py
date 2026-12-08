
import torch
from models.iTransformer import Model

class Cfg:
    def __init__(self, enc):
        self.enc_in = enc; self.seq_len = 336; self.pred_len = 48
        self.d_model = 256; self.d_ff = 1024; self.e_layers = 2; self.n_heads = 8
        self.dropout = 0.1; self.factor = 1; self.embed = 128; self.output_attention = False
        self.activation = 'gelu'; self.use_norm = 1; self.class_strategy = 'projection'

for enc in (7, 325):
    m = Model(Cfg(enc))
    n = sum(p.numel() for p in m.parameters())
    print('iTransformer C=%d params=%d' % (enc, n))
