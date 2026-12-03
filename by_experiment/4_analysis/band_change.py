# -*- coding: utf-8 -*-
"""How much does the energy of the dominant bins move from one window to the next?"""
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


def band_change(name):
    df = pd.read_csv(os.path.join(DATA, name + '.csv'))
    cols = [c for c in df.columns if c not in ('date', 'time', 'Date', 'Time')]
    x = df[cols].to_numpy(dtype=np.float32)
    x = x[~np.isnan(x).any(axis=1)][:, :MAXCH].T
    step = max(1, (x.shape[1] - L) // NW)
    prev, rel, logd = None, [], []
    for st in range(0, x.shape[1] - L, step):
        mag = np.abs(np.fft.rfft(x[:, st:st + L], axis=1, norm='ortho'))[:, 1:]   # drop DC
        if prev is not None:
            k = np.argsort(-prev, axis=1)[:, :20]
            take = lambda a: np.take_along_axis(a, k, axis=1)
            rel.append(np.abs(np.log(take(mag) + 1e-9) - np.log(take(prev) + 1e-9)).mean())
            logd.append(0.0)
        prev = mag
        if len(rel) >= NW - 1:
            break
    return float(np.mean(rel)), float(np.mean(logd))


print('%-11s %14s %14s' % ('dataset', 'top20 log-dist', ''))
for k in TRAFFIC + CONTRAST:
    r, l = band_change(k)
    print('%-11s %14.3f %14.3f  %s' % (k, r, l, 'TRAFFIC' if k in TRAFFIC else ''))
