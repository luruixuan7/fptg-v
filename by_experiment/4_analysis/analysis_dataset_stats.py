#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Dataset statistics that motivate the three branches of FPTG-V (paper Section III).

Every metric is computed at the lookback used in all experiments, L = 336.

  1. spectral breadth   energy_below_10pct
        Per window and per channel the power spectrum is normalised to unit area;
        the metric is the mean share of energy that falls in the lowest tenth of
        the frequency bins.  A small value means the spectrum is broad and a
        fixed low-pass cut would discard signal; a value near 1 means it is
        concentrated enough to truncate.

  2. phase coherence    phase_coherence
        For each window and channel the dominant non-DC bin is located; the phase
        increment between that bin in consecutive (non-overlapping) windows is
        taken, and the metric is the circular concentration
        |mean(exp(j * dphi))| averaged over channels and window pairs.
        Near 1 = the dominant component keeps a predictable phase; near 0 = it
        drifts at random.

  3. amplitude stability  amp_cv
        Per channel, the relative variation (std/mean) of the dominant amplitude
        across windows, averaged over channels.  Small = a rotation can fix the
        phase without also fixing the magnitude.

  4. cross-variate rank   mean_corr, eff_rank, ratio
        Correlation matrix of the channels (time subsampled for memory);
        eff_rank = exp(entropy of the normalised covariance spectrum), i.e. how
        many independent directions the network really occupies, and ratio
        divides it by the channel count.

  5. temporal drift       low_ratio_mean, low_ratio_std
        The first sensor is split into fifteen segments and the share of energy
        below a tenth of the bins is measured in each; the mean and standard
        deviation over the fifteen segments describe how stable the spectrum is
        over time (Table I of the paper).

  6. cross-channel spread low_share_channel_std, low_share_channel_range
        The low-frequency share is computed per channel and then its standard
        deviation and its full range across channels are reported: how much two
        sensors of the same network disagree about where their energy sits.

Usage
-----
    python analysis_dataset_stats.py [DATA_DIR] [-o OUT_DIR]

DATA_DIR defaults to ../8_dataset and must contain the csv files listed below.

Outputs
-------
    dataset_analysis.json   nested dict {dataset: {metric: value}}
    dataset_analysis.csv    one row per dataset
"""
import argparse
import csv
import json
import os
import sys

import numpy as np
import pandas as pd

L = 336
CUT = 0.10          # "a tenth of the bins"
NSEG = 15           # segments for the drift statistic
MAX_WINDOWS = 400   # cap for the expensive spectral pass
MAX_CORR_ROWS = 4000

DATASETS = [
    # (name, file, block)
    ('PEMS03', 'PEMS03.csv', 'traffic'),
    ('PEMS04', 'PEMS04.csv', 'traffic'),
    ('PEMS07', 'PEMS07.csv', 'traffic'),
    ('PEMS08', 'PEMS08.csv', 'traffic'),
    ('PEMS-BAY', 'PEMS-BAY.csv', 'traffic'),
    ('Traffic', 'traffic.csv', 'traffic'),
    ('ETTh1', 'ETTh1.csv', 'non-traffic'),
    ('ETTh2', 'ETTh2.csv', 'non-traffic'),
    ('ETTm1', 'ETTm1.csv', 'non-traffic'),
    ('ETTm2', 'ETTm2.csv', 'non-traffic'),
    ('Weather', 'weather.csv', 'non-traffic'),
    ('Exchange', 'exchange_rate.csv', 'non-traffic'),
    ('Solar', 'solar.csv', 'non-traffic'),
    ('Electricity', 'electricity.csv', 'analysis-only'),
]


def load(path):
    """Read one dataset csv; the first column is the timestamp index."""
    df = pd.read_csv(path, index_col=0)
    x = df.values.astype(np.float64)
    del df
    return x[:, x.std(0) > 1e-8]


def spectral_breadth(x):
    """Mean share of energy in the lowest tenth of the bins, over windows/channels."""
    n = x.shape[0]
    step = max(1, n // MAX_WINDOWS)
    vals = []
    for st in range(0, max(1, n - L), step):
        w = x[st:st + L]
        if w.shape[0] < L:
            break
        z = (w - w.mean(0)) / (w.std(0) + 1e-12)
        p = np.abs(np.fft.rfft(z, axis=0)) ** 2
        p /= p.sum(0, keepdims=True) + 1e-12
        k = max(1, int(p.shape[0] * CUT))
        vals.append(float(p[:k].sum(0).mean()))
    return float(np.mean(vals)) if vals else float('nan')


def phase_and_amplitude(x):
    """Circular concentration of the dominant phase increment and its amplitude CV."""
    n = x.shape[0]
    nw = n // L
    conc, amps, prev = [], [], None
    for i in range(nw):
        w = x[i * L:(i + 1) * L]
        z = (w - w.mean(0)) / (w.std(0) + 1e-12)
        f = np.fft.rfft(z, axis=0)
        p = np.abs(f) ** 2
        dom = np.argmax(p[1:], axis=0) + 1
        idx = np.arange(f.shape[1])
        cur = np.angle(f[dom, idx])
        amps.append(np.abs(f[dom, idx]))
        if prev is not None:
            d = np.angle(np.exp(1j * (cur - prev)))
            conc.append(float(abs(np.exp(1j * d).mean())))
        prev = cur
    A = np.array(amps)
    cv = float(np.mean(A.std(0) / (A.mean(0) + 1e-12)))
    return (float(np.mean(conc)) if conc else float('nan')), cv


def cross_variate(x):
    """Mean correlation and effective rank of the channel correlation matrix."""
    step = max(1, x.shape[0] // MAX_CORR_ROWS)
    xs = x[::step]
    z = (xs - xs.mean(0)) / (xs.std(0) + 1e-12)
    c = np.corrcoef(z, rowvar=False)
    n = c.shape[0]
    iu = np.triu_indices(n, k=1)
    mean_abs = float(np.nanmean(np.abs(c[iu])))
    mean_r = float(np.nanmean(c[iu]))
    s = np.linalg.svd(z, compute_uv=False)
    pr = (s ** 2) / (s ** 2).sum()
    eff = float(np.exp(-(pr * np.log(pr + 1e-12)).sum()))
    return mean_abs, mean_r, eff, eff / n


def drift(x):
    """Low-frequency share over fifteen segments of the first sensor."""
    seg = x[:, 0]
    ln = len(seg) // NSEG
    shares = []
    for i in range(NSEG):
        w = seg[i * ln:(i + 1) * ln]
        if len(w) < 32:
            continue
        z = (w - w.mean()) / (w.std() + 1e-12)
        p = np.abs(np.fft.rfft(z)) ** 2
        p /= p.sum() + 1e-12
        k = max(1, int(len(p) * CUT))
        shares.append(float(p[:k].sum()))
    return float(np.mean(shares)), float(np.std(shares))


def channel_spread(x):
    """Std and range across channels of the per-channel low-frequency share."""
    n = x.shape[0]
    step = max(1, n // MAX_WINDOWS)
    acc = np.zeros(x.shape[1])
    cnt = 0
    for st in range(0, max(1, n - L), step):
        w = x[st:st + L]
        if w.shape[0] < L:
            break
        z = (w - w.mean(0)) / (w.std(0) + 1e-12)
        p = np.abs(np.fft.rfft(z, axis=0)) ** 2
        p /= p.sum(0, keepdims=True) + 1e-12
        k = max(1, int(p.shape[0] * CUT))
        acc += p[:k].sum(0)
        cnt += 1
    vals = acc / max(1, cnt)
    return float(vals.std()), float(vals.max() - vals.min())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('data_dir', nargs='?',
                    default=os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '8_dataset'))
    ap.add_argument('-o', '--out', default=os.path.dirname(os.path.abspath(__file__)))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    out = {}
    for name, fn, block in DATASETS:
        path = os.path.join(args.data_dir, fn)
        if not os.path.exists(path):
            print('skip (missing):', name, file=sys.stderr)
            continue
        x = load(path)
        sb = spectral_breadth(x)
        pc, cv = phase_and_amplitude(x)
        ma, mr, eff, ratio = cross_variate(x)
        lm, ls = drift(x)
        cs, cr = channel_spread(x)
        out[name] = dict(block=block, channels=int(x.shape[1]), rows=int(x.shape[0]),
                         energy_below_10pct=sb, phase_coherence=pc, amp_cv=cv,
                         mean_abs_corr=ma, mean_corr=mr, eff_rank=eff, ratio=ratio,
                         low_ratio_mean=lm, low_ratio_std=ls,
                         low_share_channel_std=cs, low_share_channel_range=cr)
        print('%-12s ch=%-4d energy<10%%=%.3f  R=%.3f  CV=%.2f  r=%.3f  rank=%.2f  drift=%.3f+-%.3f  chstd=%.3f'
              % (name, x.shape[1], sb, pc, cv, mr, eff, lm, ls, cs), flush=True)

    jpath = os.path.join(args.out, 'dataset_analysis.json')
    io = open(jpath, 'w', encoding='utf-8', newline='\n')
    io.write(json.dumps(out, indent=1, sort_keys=True) + '\n')
    io.close()

    cols = ['dataset', 'block', 'channels', 'rows', 'energy_below_10pct', 'phase_coherence',
            'amp_cv', 'mean_abs_corr', 'mean_corr', 'eff_rank', 'ratio',
            'low_ratio_mean', 'low_ratio_std', 'low_share_channel_std', 'low_share_channel_range']
    cpath = os.path.join(args.out, 'dataset_analysis.csv')
    with open(cpath, 'w', encoding='utf-8', newline='') as f:
        w = csv.writer(f)
        w.writerow(cols)
        for k in sorted(out):
            v = out[k]
            w.writerow([k, v['block'], v['channels'], v['rows']] +
                       ['%.6f' % v[c] for c in cols[4:]])
    print('\nwrote', jpath)
    print('wrote', cpath)


if __name__ == '__main__':
    main()
