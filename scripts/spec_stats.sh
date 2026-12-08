set -u
cd /home/project/data/fptg2
/home/vipuser/anaconda3/bin/python - <<'PY'
import numpy as np, pandas as pd, json

files = [('PEMS07', 'PEMS07.csv'), ('PEMS08', 'PEMS08.csv'), ('PEMS-BAY', 'PEMS-BAY.csv'),
         ('Traffic', 'traffic.csv')]
out = {}
for name, fn in files:
    df = pd.read_csv('dataset/' + fn, index_col=0)
    x = df.values.astype(np.float64)
    L = 336
    step = max(1, x.shape[0] // 600)
    starts = range(0, x.shape[0] - L, step * L)
    conc, circ = [], []
    for st in starts:
        w = x[st:st + L]
        w = w[:, w.std(0) > 1e-8]
        if w.shape[1] == 0:
            continue
        z = (w - w.mean(0)) / (w.std(0) + 1e-12)
        f = np.fft.rfft(z, axis=0)
        p = np.abs(f) ** 2
        p = p / (p.sum(0, keepdims=True) + 1e-12)
        k = max(1, p.shape[0] // 10)
        conc.append(float(p[:k].sum(0).mean()))
        # circular concentration of the dominant bin's phase across channels
        dom = np.argmax(p, axis=0)
        ph = np.angle(f[dom, np.arange(f.shape[1])])
        circ.append(float(abs(np.exp(1j * ph).mean())))
        del df
    out[name] = dict(energy_below_10pct=float(np.mean(conc)), circular=float(np.mean(circ)))
    del x
print(json.dumps(out, indent=1))
open('spec_stats.json', 'w').write(json.dumps(out, indent=1))
PY
