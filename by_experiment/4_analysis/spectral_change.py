# -*- coding: utf-8 -*-
"""Is the spectrum of a window really different from the next one?
Measure a direct spectral distance, not the low-frequency share proxy."""
import os
import numpy as np
import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.environ.get('FPTG_DATA', os.path.join(_HERE, '..', '8_dataset'))
TRAFFIC = ['PEMS03', 'PEMS04', 'PEMS07', 'PEMS08', 'PEMS-BAY', 'Traffic']
CONTRAST = ['Electricity', 'ETTh1', 'ETTm2', 'Weather', 'Solar']
L = 336
NW = 40
MAXCH = 32


def spectral_change(name):
    df = pd.read_csv(os.path.join(DATA, name + '.csv'))
    cols = [c for c in df.columns if c not in ('date', 'time', 'Date', 'Time')]
    x = df[cols].to_numpy(dtype=np.float32)
    x = x[~np.isnan(x).any(axis=1)][:, :MAXCH].T
    step = max(1, (x.shape[1] - L) // NW)
    prev, dists, low = None, [], []
    for st in range(0, x.shape[1] - L, step):
        seg = x[:, st:st + L]
        mag = np.abs(np.fft.rfft(seg, axis=1, norm='ortho'))
        p = mag / (mag.sum(axis=1, keepdims=True) + 1e-12)          # distribution over bins
        low.append(p[:, : len(p[0]) // 10].sum(axis=1).mean())
        if prev is not None:
            cos = (p * prev).sum(axis=1) / (np.linalg.norm(p, axis=1) * np.linalg.norm(prev, axis=1) + 1e-12)
            dists.append((1 - cos).mean())
        prev = p
        if len(dists) >= NW - 1:
            break
    return float(np.mean(dists)), float(np.std(low)), float(np.mean(low))


print('%-11s %12s %12s %12s' % ('dataset', 'spectral-dist', 'low-share-mean', 'low-share-std'))
for k in TRAFFIC + CONTRAST:
    d, sd, mu = spectral_change(k)
    tag = 'TRAFFIC' if k in TRAFFIC else ''
    print('%-11s %12.4f %12.3f %12.4f  %s' % (k, d, mu, sd, tag))
