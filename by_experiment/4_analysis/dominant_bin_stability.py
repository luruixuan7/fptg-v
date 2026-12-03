# -*- coding: utf-8 -*-
"""Item 19 diagnostic: how often does the dominant bin switch between consecutive windows, and what
does the phase coherence become at a fixed daily bin? Analysis over the local datasets only."""
import os
import numpy as np
import pandas as pd

DATA = r'E:\project1\time7\project2\by_experiment\8_dataset'
TRAFFIC = ['PEMS03', 'PEMS04', 'PEMS07', 'PEMS08', 'PEMS-BAY', 'Traffic']
FILES = {'Traffic': 'traffic.csv'}
L = 336
NW = 40
MAXCH = 32


def circ_r(angles):
    return float(np.abs(np.exp(1j * angles).mean()))


def measure(name):
    fn = FILES.get(name, name + '.csv')
    df = pd.read_csv(os.path.join(DATA, fn))
    cols = [c for c in df.columns if c not in ('date', 'time', 'Date', 'Time')]
    x = df[cols].to_numpy(dtype=np.float32)
    x = x[~np.isnan(x).any(axis=1)][:, :MAXCH].T
    step = max(1, (x.shape[1] - L) // NW)
    switches, total = 0, 0
    inc = []           # phase increment at the re-picked dominant bin (as the paper measured)
    inc_fixed = []     # phase increment at the fixed daily bin k=14
    prev_bin = None
    prev_ph14 = None
    for st in range(0, x.shape[1] - L, step):
        seg = x[:, st:st + L]
        spec = np.fft.rfft(seg, axis=1, norm='ortho')
        p = np.abs(spec[:, 1:]) ** 2
        dom = np.argmax(p, axis=1) + 1
        if prev_bin is not None:
            switches += int((dom != prev_bin).sum())
            total += dom.shape[0]
            same = dom == prev_bin
            if same.any():
                # increment of the current dominant bin where it stayed the same
                k = dom[same]
                idx = np.arange(same.shape[0])[same]
                cur = np.angle(spec[idx, k])
                prev = np.angle(prev_spec[idx, k])
                inc.append(np.mod(cur - prev, 2 * np.pi))
            # fixed-bin increment at k=14
            cur14 = np.angle(spec[:, 14])
            inc_fixed.append(np.mod(cur14 - prev_ph14, 2 * np.pi))
        prev_bin = dom
        prev_spec = spec
        prev_ph14 = np.angle(spec[:, 14])
        if total >= (NW - 1) * MAXCH:
            break
    switch_rate = switches / max(total, 1)
    r_repick = circ_r(np.concatenate(inc)) if inc else np.nan
    r_fixed = circ_r(np.concatenate(inc_fixed))
    return switch_rate, r_repick, r_fixed


print('%-10s %10s %12s %12s' % ('dataset', 'switch%', 'R picked', 'R fixed k=14'))
for name in TRAFFIC:
    sw, rr, rf = measure(name)
    print('%-10s %10.1f %12.3f %12.3f' % (name, 100 * sw, rr, rf))
