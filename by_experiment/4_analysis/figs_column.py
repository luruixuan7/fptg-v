# -*- coding: utf-8 -*-
"""Redraw both analysis figures at column width so the text stays ~7 pt in print."""
import os, json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

_HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.environ.get('FPTG_DATA', os.path.join(_HERE, '..', '8_dataset'))
ANA = os.path.join(_HERE, 'dataset_analysis.json')
OUT2 = os.environ.get('FPTG_FIGS', os.path.join(_HERE, 'Figure2.png'))
OUT5 = os.environ.get('FPTG_FIGS', os.path.join(_HERE, 'Figure5.png'))

L, NW, MAXCH = 336, 24, 96
TRAFFIC = ['PEMS03', 'PEMS04', 'PEMS07', 'PEMS08', 'PEMS-BAY', 'Traffic']
CONTRAST = ['Electricity', 'ETTh1', 'Solar']

plt.rcParams.update({'font.size': 7, 'font.family': 'DejaVu Sans', 'axes.linewidth': 0.7,
                     'xtick.labelsize': 6.5, 'ytick.labelsize': 6.5})


def mean_spectrum(name):
    df = pd.read_csv(os.path.join(DATA, name + '.csv'))
    cols = [c for c in df.columns if c not in ('date', 'time', 'Date', 'Time')]
    x = df[cols].to_numpy(dtype=np.float32)
    x = x[~np.isnan(x).any(axis=1)][:, :MAXCH].T
    step = max(1, (x.shape[1] - L) // NW)
    acc, n = np.zeros(L // 2 + 1), 0
    for st in range(0, x.shape[1] - L, step):
        mag = np.abs(np.fft.rfft(x[:, st:st + L], axis=1, norm='ortho'))
        acc += (mag / (mag[:, :1] + 1e-8)).mean(axis=0)
        n += 1
        if n >= NW:
            break
    return acc / max(n, 1)


# ---------------- Fig. 2 ----------------------------------------------------
fig, ax = plt.subplots(figsize=(3.5, 2.35))
colors = ['#1f77b4', '#d62728', '#2ca02c', '#9467bd', '#8c564b', '#e377c2']
for c, name in zip(colors, TRAFFIC):
    ax.semilogy(np.arange(L // 2 + 1), mean_spectrum(name), lw=1.0, color=c, label=name)
for name in CONTRAST:
    ax.semilogy(np.arange(L // 2 + 1), mean_spectrum(name), lw=0.7, ls='--', color='#8a8a8a',
                label=name + '*')
ax.set_xlabel('Frequency bin', fontsize=7)
ax.set_ylabel('Norm. magnitude (log)', fontsize=7)
ax.set_xlim(0, L // 2)
ax.grid(True, ls=':', lw=0.4, color='#dddddd')
ax.legend(ncol=2, fontsize=5.2, frameon=True, framealpha=0.85, handlelength=1.4,
          columnspacing=0.8, borderpad=0.3, loc='upper right')
fig.tight_layout(pad=0.2)
fig.savefig(OUT2, dpi=600)
print('wrote', OUT2, os.path.getsize(OUT2))

# ---------------- Fig. 5 ----------------------------------------------------
a = json.load(open(ANA, encoding='utf-8'))
OFF = {'PEMS03': (0, 8), 'PEMS04': (0, -13), 'PEMS07': (-20, -13),
       'PEMS08': (-33, 5), 'PEMS-BAY': (6, 3), 'Traffic': (6, -9)}
OFFC = {'ETTh1': (4, -8), 'ETTm2': (4, -8), 'Weather': (4, -8)}
CONTRAST5 = ['ETTh1', 'ETTm2', 'Weather']

fig, ax = plt.subplots(figsize=(3.5, 2.2))
ax.scatter([a[k]['phase_coherence'] for k in CONTRAST5], [a[k]['amp_cv'] for k in CONTRAST5],
           s=26, marker='^', c='#b0b0b0', edgecolor='#666666', zorder=2, label='non-traffic')
ax.scatter([a[k]['phase_coherence'] for k in TRAFFIC], [a[k]['amp_cv'] for k in TRAFFIC],
           s=34, c='#1f5fa8', edgecolor='#123a66', zorder=3, label='traffic')
for k, off in OFF.items():
    ax.annotate(k, (a[k]['phase_coherence'], a[k]['amp_cv']), textcoords='offset points',
                xytext=off, fontsize=5.3, color='#123a66')
for k, off in OFFC.items():
    ax.annotate(k, (a[k]['phase_coherence'], a[k]['amp_cv']), textcoords='offset points',
                xytext=off, fontsize=5.3, color='#555555')
ax.set_xlim(0.38, 1.05)
ax.set_ylim(0.05, 0.33)
ax.set_xlabel('Phase coherence $R$', fontsize=7)
ax.set_ylabel('Amplitude variation $CV$', fontsize=7)
ax.grid(True, ls=':', lw=0.4, color='#dddddd')
ax.legend(loc='upper left', frameon=False, fontsize=5.6, handletextpad=0.3, borderpad=0.1,
          labelspacing=0.25)
fig.tight_layout(pad=0.2)
fig.savefig(OUT5, dpi=600)
print('wrote', OUT5, os.path.getsize(OUT5))
