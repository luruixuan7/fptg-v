# -*- coding: utf-8 -*-
"""Efficiency measurements on the server GPU: parameters, inference latency, peak memory, throughput
for FPTG-V, iTransformer, DLinear, TexFilter, PatchTST at C = 170/325/862/883, T = 48/336/720."""
import io
import os
import sys
import time

import torch

sys.path.insert(0, '/home/project/data/fptg2')
os.chdir('/home/project/data/fptg2')

OUT = io.StringIO()


def log(*a):
    line = ' '.join(str(x) for x in a)
    OUT.write(line + '\n')
    print(line, flush=True)


class Args:
    task_name = 'long_term_forecast'
    embed_size = 128
    hidden_size = 256
    pred_len2 = None
    seq_len = 336
    label_len = 48
    d_model = 256
    d_ff = 1024
    e_layers = 2
    n_heads = 8
    dropout = 0.1
    embed = 'timeF'
    freq = 'h'
    enc_in = 1
    c_out = 1
    activation = 'gelu'
    output_attention = False
    factor = 1
    moving_avg = 25
    distil = True
    individual = 0
    top_k = 5
    num_kernels = 6
    fc_dropout = 0.1
    head_dropout = 0.0
    bucket_size = 4
    n_hashes = 4
    p_hidden_dims = [128, 128]
    p_hidden_layers = 2


MODELS = {}


def build(name, enc_in, pred_len, bs):
    a = Args()
    a.enc_in = enc_in
    a.pred_len = pred_len
    if name == 'FPTG-V':
        from models.MixFLinearX8 import Model
        m = Model(a)
    elif name == 'iTransformer':
        from models.iTransformer import Model
        m = Model(a)
    elif name == 'DLinear':
        from models.DLinear import Model
        m = Model(a)
    elif name == 'TexFilter':
        from models.TexFilter import Model
        m = Model(a)
    elif name == 'PatchTST':
        from models.PatchTST import Model
        m = Model(a)
    m = m.cuda().eval()
    x = torch.randn(bs, a.seq_len, enc_in).cuda()
    return m, x


for name in ('DLinear', 'TexFilter'):
    for C in (170, 325, 862, 883):
        for T in (48, 336, 720):
            try:
                m, x = build(name, C, T, 1)
            except Exception as ex:
                log('%-10s C=%-4d T=%-4d FAILED %s' % (name, C, T, ex))
                continue
            params = sum(p.numel() for p in m.parameters())
            with torch.no_grad():
                # warm up
                for _ in range(3):
                    m(x, None, None, None)
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                t0 = time.time()
                for _ in range(10):
                    m(x, None, None, None)
                torch.cuda.synchronize()
                lat = (time.time() - t0) / 10 * 1000
                mem = torch.cuda.max_memory_allocated() / 1e6
            bs = 32 if C <= 325 else 8
            try:
                m2, x2 = build(name, C, T, bs)
                with torch.no_grad():
                    m2(x2, None, None, None)
                    torch.cuda.synchronize()
                    t0 = time.time()
                    for _ in range(10):
                        m2(x2, None, None, None)
                    torch.cuda.synchronize()
                    thr = bs * 10 / (time.time() - t0)
            except Exception:
                thr = float('nan')
            log('RESULT %-10s C=%-4d T=%-4d params=%d lat_ms=%.2f mem_MB=%.0f thr_sps=%.1f'
                % (name, C, T, params, lat, mem, thr))

io.open('/home/project/data/fptg2/efficiency_results.txt', 'w').write(OUT.getvalue())
log('WROTE efficiency_results4.txt')
