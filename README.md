# FPTG-V: Frequency–Phase–Temporal–Gating Forecaster with a Variate Branch

FPTG-V is a multivariate time-series forecaster built for **traffic networks** read as one wide
multivariate series (hundreds of sensors, horizons from four hours to one month depending on the
sampling frequency). Each of its four branches is
admitted by a measured property of the data, not by assumption, and the parameters that carry the
forecast are sized by the lookback and the horizon rather than by the sensor count.

**Headline results** (one run per cell, protocol below, every number verified cell-by-cell against
the raw CSVs in `results/csv/`):

- Traffic, 13-model field: **28 of 60 comparisons won (46.7%)**, iTransformer 22; wins on **all six**
  traffic networks (PEMS03/04/07/08, PEMS-BAY, Traffic).
- Thirteen benchmarks overall: **50 of 130 comparisons (38.5%)**, more than twice the runner-up.
- vs. six further baselines retrained under the same protocol (FACT, FAiT, FreDN, FreTS, PatchTST,
  DTFMixer), evaluated separately from the primary 13-model field and not counted in the 130-comparison
  tally: on traffic only FACT fits the grid and takes one cell; over the cells both sides run, the
  newer frequency baselines lead on the seven general benchmarks (FreTS 23/30, FAiT 27/34, FreDN 21/28,
  DTFMixer 18/25, PatchTST 24/35, FACT 17/32 against FPTG-V), which the paper reports as
  *domain-specific* rather than as an advantage.
- Ablations (Table IV, single runs at seed 2021, cell-by-cell verified against `results/csv/`):
  removing the cross-variate branch costs **+14.2%/+23.1%** MSE (PEMS-BAY, P=48/P=336) and averages
  **+5.5%**; the per-bin bypass control averages **+3.9%**. The two further seeds measured on
  PEMS08@48 give +4.6%/+0.5% for the cross-variate removal (main run +2.2%) and +15.2%/+11.9% for the
  per-bin control (main run +8.5%): the direction reproduces at every seed while the magnitude varies.
  Phase controls (seed-matched): removing the branch changes the error by −0.1% to +3.7%, removing
  only the gain by −0.9% to +0.6%, and the linear head alone by −0.9% to +0.9% — every delta lies
  inside the run-to-run noise floor, so the fixed rotation is reported as a horizon-conditioned
  inductive bias kept at negligible cost, not as a measured gain.

## Repository layout

```
FPTG-V/
├── models/            model zoo (see below)
├── layers/ exp/ utils/ data_provider/
├── run.py             entry point (extended with --patch_len/--stride, --freq)
├── data_factory.py    dataset loading (val/test evaluated without shuffle)
├── ext_baselines/     FACT, FAiT, FreDN, DTFMixer sources (code only, third-party)
├── scripts/           queue/worker/train scripts used for the 640-cell grid + endgame runner
├── results/csv/       canonical per-run results (see below)
├── results/best_results/  per-cell best-test text outputs (ext models)
├── data/              dataset_descriptions.csv only (the CSVs themselves are not in this repo)
├── requirements.txt
└── README.md
```

### Model zoo (`models/`)
- **Main model**: `MixFLinear.py` — registered as `MixFLinearX8` (= FPTG-V).
- **Ablations**: `MixFLinearAblBin/X V/Phase/FiLM/Temp/Freq/Head`, `MixFLinear_noFiLM/noPhase/shallowFreq/singlePred`,
  `MixFLinear_freqOnly`, `MixFLinear_freqRetain_025/050/075`, `MixFLinear_depth1/2/4/5`, `MixFLinearX2..X9`.
- **Phase controls**: `MixFLinearPhaseLinear/NoAmp/NoRot`.
- **Field baselines**: iTransformer, TexFilter, PaiFilter (FilterNet), PatchTST, FreTS, FITS, DLinear,
  RLinear, GLinear, MixLinear, Informer, Autoformer, FEDformer, Pyraformer (+ TSF/tslib variants).
- **ext_baselines/**: FACT, FAiT, FreDN, DTFMixer (their own repos' code; see each subfolder's README).

## Quick start

```bash
pip install -r requirements.txt
mkdir -p dataset && cd dataset
# download the benchmarks (PEMS03/04/07/08, PEMS-BAY, Traffic, ETTh1/h2, ETTm1/m2, Exchange, Weather,
# Solar, Electricity) as CSVs; see data/dataset_descriptions.csv for sensors/sampling.
cd ..
python -u run.py --model MixFLinearX8 --data PEMS08 --pred_len 96 --seq_len 336 \
  --lr 0.001 --seed 2021 --batch_size 16 --epochs 15 --patience 5
```

Model-specific notes: PatchTST needs `--patch_len 16 --stride 8`; FACT needs `--freq h` and its own
flags; ext models run from their folders in `ext_baselines/`.

## Protocol (every cell in this repo)

- Lookback `L=336`; horizons `T ∈ {48, 96, 192, 336, 720}`; one run per cell, seed 2021.
- Adam, lr 0.001 halved per epoch, ≤15 epochs, early stop patience 5; no per-model tuning.
- Batch size 32 (small benchmarks) / 16 (mid) / 8 (widest); val and test evaluated without shuffle.
- Seed study re-runs the traffic grid with seeds 2022/2023 (see `results/csv/results_r2_seeds.csv`).

## Results files

| File | Content |
|---|---|
| `results/csv/results_r2_wA.csv`, `results_r2_wB.csv` | main queue, one row per finished cell (model, dataset, P, seed, MSE, MAE) |
| `results/csv/results_r2_ext.csv` | ext queue (FACT/FAiT/FreDN/DTFMixer) |
| `results/csv/results_r2_seeds.csv` | multi-seed runs |
| `results/csv/results_r2_skipped.csv` | every cell that did not fit the 10 GB GPU / 16 GB RAM at L=336, with the SKIP_MEM reason (dmesg-verified OOMs) |
| `results/csv/main_grid.csv`, `results_master.csv`, `results_seedprobe.csv` | consolidated grids used for the paper tables |

## Hardware limits (disclosed, not hidden)

Cells that could not run on the 10 GB GPU / 16 GB RAM are recorded in
`results/csv/results_r2_skipped.csv` — PatchTST & FreTS on the ≥300-sensor networks, FAiT/FreDN/DTFMixer
beyond 300 sensors and on Solar, DTFMixer only on the seven-channel sets, FACT test-phase on the
wide/long cells, FreTS/FAiT/DTFMixer on Solar.

## Attribution

The training harness derives from the Time-Series-Library layout; the baseline implementations
(TexFilter, PaiFilter/FilterNet, PatchTST, FreTS, FACT, FAiT, FreDN, DTFMixer, the TSF variants)
are the respective authors' code, retrained here under one protocol. See the subfolder READMEs for
their original licenses. FPTG-V itself (models/MixFLinear*.py) is this project's implementation.
