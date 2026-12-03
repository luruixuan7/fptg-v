# -*- coding: utf-8 -*-
"""Fig. 2 redrawn traffic-first: the six traffic benchmarks solid, three non-traffic benchmarks grey."""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

_HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.environ.get('FPTG_DATA', os.path.join(_HERE, '..', '8_dataset'))
OUT = os.environ.get('FPTG_FIGS', os.path.join(_HERE, 'Figure2.png'))
L = 336
NW = 24          # windows per series
MAXCH = 96       # channels used for the average

TRAFFIC = ['PEMS03', 'PEMS04', 'PEMS07', 'PEMS08', 'PEMS-BAY', 'Traffic']
CONTRAST = ['Electricity', 'ETTh1', 'Solar']


def mean_spectrum(name):
    p = os.path.join(DATA, name + '.csv')
    df = pd.read_csv(p)
    cols = [c for c in df.columns if c not in ('date', 'time', 'Date', 'Time')]
    x = df[cols].to_numpy(dtype=np.float32)
    x = x[~np.isnan(x).any(axis=1)]
    ch = min(len(cols), MAXCH)
    x = x[:, :ch].T                      # (C, N)
    step = max(1, (x.shape[1] - L) // NW)
    acc = np.zeros(L // 2 + 1)
    n = 0
    for s in range(0, x.shape[1] - L, step):
        seg = x[:, s:s + L]
        mag = np.abs(np.fft.rfft(seg, axis=1, norm='ortho'))
        acc += (mag / (mag[:, :1] + 1e-8)).mean(axis=0)
        n += 1
        if n >= NW:
            break
    return acc / max(n, 1)


plt.rcParams.update({'font.size': 10, 'font.family': 'DejaVu Sans', 'axes.linewidth': 0.9})
fig, ax = plt.subplots(figsize=(7.4, 4.9))
colors = ['#1f77b4', '#d62728', '#2ca02c', '#9467bd', '#8c564b', '#e377c2']
for c, name in zip(colors, TRAFFIC):
    sp = mean_spectrum(name)
    ax.semilogy(np.arange(len(sp)), sp, lw=1.5, color=c, label=name)
for name in CONTRAST:
    sp = mean_spectrum(name)
    ax.semilogy(np.arange(len(sp)), sp, lw=1.1, ls='--', color='#888888', label=name + ' (non-traffic)')
ax.set_xlabel('Frequency bin index')
ax.set_ylabel('Normalised magnitude (log)')
ax.set_xlim(0, L // 2)
ax.grid(True, which='major', ls=':', lw=0.6, color='#dddddd')
ax.legend(ncol=3, fontsize=8.5, frameon=False, loc='upper right')
fig.tight_layout()
fig.savefig(OUT, dpi=260)
print('wrote', OUT, os.path.getsize(OUT), 'B')
