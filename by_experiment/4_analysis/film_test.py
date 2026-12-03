# -*- coding: utf-8 -*-
"""Decisive test for the FiLM argument:
is the window-to-window change a global rescaling, or a real redistribution among bins?
If the change is only a scale, RevIN removes it and conditioning on the spectrum buys nothing."""
import os
import numpy as np
import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.environ.get('FPTG_DATA', os.path.join(_HERE, '..', '8_dataset'))
TRAFFIC = ['PEMS03', 'PEMS04', 'PEMS07', 'PEMS08', 'PEMS-BAY', 'Traffic']
L, NW, MAXCH = 336, 40, 32


def analyse(name):
    df = pd.read_csv(os.path.join(DATA, name + '.csv'))
    cols = [c for c in df.columns if c not in ('date', 'time', 'Date', 'Time')]
    x = df[cols].to_numpy(dtype=np.float32)
    x = x[~np.isnan(x).any(axis=1)][:, :MAXCH].T
    step = max(1, (x.shape[1] - L) // NW)
    raw_prev, norm_prev, raw, norm = None, None, [], []
    for st in range(0, x.shape[1] - L, step):
        mag = np.abs(np.fft.rfft(x[:, st:st + L], axis=1, norm='ortho'))[:, 1:]
        p = mag / (mag.sum(axis=1, keepdims=True) + 1e-12)
        if raw_prev is not None:
            k = np.argsort(-raw_prev, axis=1)[:, :20]
            pick = lambda a: np.take_along_axis(a, k, axis=1)
            raw.append(0.5 * np.abs(p - norm_prev).sum(axis=1).mean())
            top5 = np.sort(p, axis=1)[:, -5:].sum(axis=1)
            prev5 = np.sort(norm_prev, axis=1)[:, -5:].sum(axis=1)
            norm.append(np.abs(top5 - prev5).mean() * 100)
        raw_prev, norm_prev = mag, p
        if len(raw) >= NW - 1:
            break
    return float(np.mean(raw)), float(np.mean(norm))


print('%-11s %14s %18s' % ('dataset', 'TV distance', 'top-5 share change (pp)'))
for k in TRAFFIC:
    a, b = analyse(k)
    print('%-11s %14.4f %18.2f' % (k, a, b))
