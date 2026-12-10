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
- Thirteen benchmarks overall: **50 of 130 comparisons (38.5%)**, more than twice the runner-up
  (iTransformer, 22). The count includes TexFilter on every dataset where it completed a run: on the
  traffic grid FPTG-V takes 28 of 60 (iTransformer 22, TexFilter 1) and on the seven general
  benchmarks 22 of 70.
- vs. six further baselines retrained under the same protocol (FACT, FAiT, FreDN, FreTS, PatchTST,
  DTFMixer), evaluated separately from the primary field and not counted in the 130-comparison
  tally: over the common traffic cells (MSE and MAE each counted), FPTG-V wins 41 of the 50 FACT
  cells and all ten common cells of each of FAiT, FreTS and PatchTST (all on PEMS08; FreDN and
  DTFMixer did not run on traffic); over all common cells, FACT wins 33 of 64 against FPTG-V,
  FAiT 61 of 68, FreDN 42 of 56, FreTS 42 of 60, DTFMixer 33 of 50 and PatchTST 45 of 70, which
  the paper reports as *domain-specific* rather than as an advantage.
- Ablations (Table VI, single runs at seed 2021, cell-by-cell verified against `results/csv/`):
  removing the cross-variate branch costs **+14.2%/+23.1%** MSE (PEMS-BAY, P=48/P=336) and averages
  **+5.5%**; the per-bin bypass control averages **+3.9%**. The two further seeds measured on
  PEMS08@48 give +4.6%/+0.5% for the cross-variate removal (main run +3.2%) and +15.2%/+11.9% for the
  per-bin control (main run +8.5%): the direction reproduces at every seed while the magnitude varies.
  Phase controls (seed-matched, seven runs published in `results/`): the controls move the error by
  −3.5% to +3.9% of MSE at the two identity cells (PEMS04/PEMS08 at P=336) and by −0.9% to +1.6% where
  the rotation is not trivial — every delta lies inside the run-to-run noise floor, so the fixed
  rotation is reported as a horizon-conditioned inductive bias kept at negligible cost, not as a
  measured gain.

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
- **Main model**: `MixFLinearX8.py` — registered as `MixFLinearX8`; this file **is FPTG-V**, the model
  the paper describes. Every paper number for the proposed model comes from this file's runs.
- **Ablations** (Table VI): `MixFLinearAblBin/XV/Phase/FiLM/Temp/Freq/Head` — one branch removed or the
  spectral transform bypassed per file; these are the paper's ablation variants.
- **Phase controls**: `MixFLinearPhaseLinear/NoAmp/NoRot` — the three seed-matched controls of the
  phase-branch analysis.
- **Development artifacts (not paper models)**: `MixFLinear.py` (the per-channel base without the
  cross-variate branch), `MixFLinearX.py`, `MixFLinearX2..X7`, `MixFLinearX9` (xv-branch iterations),
  `MixFLinear_depth1/2/4/5`, `MixFLinear_freqOnly`, `MixFLinear_freqRetain_025/050/075`,
  `MixFLinear_noFiLM/noPhase/shallowFreq/singlePred` — screening runs recorded in
  `results/results_master.csv` / `results_screen_*.csv` only; they carry no meaning in the paper.
- **Field baselines**: iTransformer, TexFilter, PaiFilter (FilterNet), PatchTST, FreTS, FITS, DLinear,
  RLinear, GLinear, MixLinear (the published 0.1K baseline), Informer, Autoformer, FEDformer,
  Pyraformer (+ TSF/tslib variants).
- **ext_baselines/**: FACT, FAiT, FreDN, DTFMixer (their own repos' code; see each subfolder's README).

## Quick start

```bash
pip install -r requirements.txt
mkdir -p dataset && cd dataset
# download the benchmarks (PEMS03/04/07/08, PEMS-BAY, Traffic, ETTh1/h2, ETTm1/m2, Exchange, Weather,
# Solar, Electricity) as CSVs; see data/dataset_descriptions.csv for sensors/sampling.
cd ..
python -u run.py \
  --model MixFLinearX8 \
  --data custom \
  --root_path ./dataset \
  --data_path PEMS08.csv \
  --features M \
  --enc_in 170 \
  --dec_in 170 \
  --c_out 170 \
  --seq_len 336 \
  --pred_len 96 \
  --learning_rate 0.001 \
  --seed 2021 \
  --batch_size 16 \
  --train_epochs 15 \
  --patience 5 \
  --freq t
```

Model-specific notes: PatchTST needs `--patch_len 16 --stride 8`; FACT needs `--freq h` and its own
flags; ext models run from their folders in `ext_baselines/`. The main model is registered as
`MixFLinearX8` in `models/MixFLinearX8.py` (the paper's FPTG-V); the ETT splits follow the loader's
chronological 12/4/4 months (train/validation/test).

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
| `results/csv/results_ablation.csv` | the ablation runs of Table VI (seven variants x twelve cells, seed 2021) |
| `results/csv/hp_results.csv`, `results/csv/lookback_results.csv` | the hyperparameter and lookback sweeps quoted in Section IV |
| `results/csv/gate_results.txt`, `results/csv/corr_stats.json`, `results/csv/train_stats.json`, `results/csv/r_same_stats.json`, `results/csv/fig3_stats.json` | the spectral, correlation and phase statistics behind Figs. 2-3 and the method text |
| `results/csv/eff_record.json` | the recorded RTX 3080 latency/memory measurements and the as-run parameter counts of Table I |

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
