# FPTG-V — experiment space

This repository holds the material behind the paper: the code that produced the numbers, the datasets it
runs on, and the assembled result tables the paper reads. It is a subset of the author's working archive
— logs, per-epoch cost logs, backups, dated snapshots and the superseded model iterations were left out;
see [Provenance](#provenance) for the full list. This file says what sits where and how to run it; the
numbers themselves are in the paper and in `results/`.

## One model, two names

The model carries the working name **`MixFLinearX8`** (`code/models/MixFLinearX8.py`). That file **is
FPTG-V**: the model the paper describes, the one every reported number comes from. Nothing was
retrained or renamed at submission time; only the label differs between the code and the paper.

| where | name used |
|---|---|
| the paper, and `results/main_grid.csv` | `FPTG-V` |
| `code/models/MixFLinearX8.py`, and the training command | `MixFLinearX8` |
| `by_experiment/1_main_traffic/traffic_results.csv`, `results_master.csv`, `results_screen_MixFLinearX8.csv`, `results_v8_nontraffic.csv`, `lookback_results.csv` | `MixFLinearX8` (raw run output, kept as produced) |
| `by_experiment/2_main_general/general_results.csv` | `FPTG-V` |

The two names denote the same rows: the 30 traffic cells that appear under both are identical in `mse`
and `mae`.

The ablation variants keep the `MixFLinearAbl*` prefix because that is how they were launched:

| variant | what it removes |
|---|---|
| `MixFLinearAblXV` | the cross-variate branch |
| `MixFLinearAblFreq` | the complex-valued spectral branch |
| `MixFLinearAblTemp` | the temporal branch |
| `MixFLinearAblFiLM` | the FiLM conditioning inside the temporal branch |
| `MixFLinearAblPhase` | the phase-advancement branch |
| `MixFLinearAblHead` | two of the three prediction heads |
| `MixFLinearAblBin` | the coupled spectrum, replaced by a per-bin mask of the same size |

`MixFLinearX2`–`X9`, `MixFLinear_depth*`, `_freqOnly`, `_freqRetain_*`, `_noFiLM`, `_noPhase`,
`_shallowFreq` and `_singlePred` were design iterations along the way to X8 and are not in the paper;
their code is not part of this repository. Their screening numbers survive inside `results_master.csv`
and `by_experiment/1_main_traffic/traffic_results.csv`, which are raw records left as produced.

**Scope of this repository.** It carries four things: the dataset files, all model code (the model
under both of its names, the ten baselines, and the ablation variants), the experiment scripts, and the
assembled result tables. What it deliberately leaves out is everything that is only a by-product: run
logs, per-epoch cost logs, dated server snapshots, `.bak` copies, the superseded `MixFLinearX*`
iterations, and the duplicate code subset under `by_experiment/5_code/`.

## Contents

| path | files | size | what it holds |
|---|---|---|---|
| `code/` | 63 | 0.33 MB | the runnable code: `models/` (32 modules: the model, 10 baselines, 7 ablation variants, wrappers), `exp/` (4), `data_provider/` (5), `utils/` (8), `layers/` (11), `run.py`, `requirements.txt` |
| `by_experiment/` | 73 | 339.0 MB | per-block result csvs, analysis scripts, queue scripts, and the datasets (338.9 MB of it) |
| `results/` | 22 | 0.14 MB | the assembled tables the paper reads, plus the raw output of 11 baselines under `baselines/` |
| `scripts/` | 7 | 0.01 MB | the queue scripts used for the locked runs |

### `by_experiment/` in detail

| path | what it holds | paper item |
|---|---|---|
| `1_main_traffic/` | `traffic_results.csv`: six traffic datasets x 12 models x 5 horizons | traffic results table, win table |
| `2_main_general/` | `general_results.csv`: seven non-traffic datasets x 12 models x 5 horizons | non-traffic results table |
| `3_ablation/` | `ablation_results.csv`, `gate_results.txt`, `hp_results.csv`: the six branch removals, the per-bin substitution, the gate probe and the hyper-parameter sweep | ablation, sensitivity and gate tables |
| `4_analysis/` | dataset statistics and the scripts that produce them (`analysis_dataset_stats.py`, `spectral_change.py`, `band_change.py`, `film_test.py`, `figs_column.py`, `fig2_traffic.py`) | Figs. 1–3, rank table |
| `6_docs/` | `DATA_INVENTORY.md`, `EXPERIMENTS.md` | size table |
| `7_scripts/` | 34 queue scripts (baselines, ablation, per-bin, lookback, cost bench, `train_locked.sh`) | — |
| `8_dataset/` | 12 dataset csv files, `MANIFEST.csv` recording source and size, `DATASETS.md` describing all 14 and how to restore the two that are missing | Section IV-A |
| `9_lookback/` | README only; its numbers are in `results/lookback_results.csv` | the lookback paragraph |

## Model names and modules

`code/exp/exp_basic.py` is the dispatcher. The name passed to `run.py` is not always the module name,
because the four Transformer baselines run through a wrapper that adapts them to the same loop:

| `--model` (and the name in the csv) | module in `code/models/` |
|---|---|
| `MixFLinearX8` (= FPTG-V) | `MixFLinearX8.py` |
| `Informer`, `Autoformer`, `FEDformer`, `Pyraformer` | `TSF_*.py`, which wrap `tslib_*.py` over `_tsf_base.py` |
| `iTransformer`, `DLinear`, `RLinear`, `GLinear`, `FITS`, `MixLinear`, `PaiFilter`, `PatchTST`, `FreTS`, `TexFilter` | the file of the same name |
| `MixFLinearAbl*` | the file of the same name |

`TSF_*.py`, `tslib_*.py` and `_tsf_base.py` are load-bearing, not leftovers. `PatchTST`, `FreTS` and
`TexFilter` were screened but are not in the final twelve-model comparison.

The dispatcher was trimmed locally to the 22 modules that remain; the server copy still lists the 21
superseded versions, so this one file differs from the server.

## Reproduce

```bash
# 1. single run of our model on one benchmark (needs the dataset csv from 8_dataset/)
cd code && python -u run.py --model MixFLinearX8 --data PEMS08 --seq_len 336 --pred_len 96

# 2. an ablation variant: swap the model name
python -u run.py --model MixFLinearAblXV --data PEMS08 --seq_len 336 --pred_len 96

# 3. the cross-variate width and head count
python -u run.py --model MixFLinearX8 --data PEMS08 --seq_len 336 --pred_len 96 --xv_dim 64 --xv_heads 4

# 4. dataset statistics (about ten minutes)
cd ../by_experiment/4_analysis && python3 analysis_dataset_stats.py ../8_dataset -o .

# 5. the figures of Section III, from the raw csv files
python3 figs_column.py && python3 fig2_traffic.py

# 6. the measurements quoted in Section III
python3 spectral_change.py && python3 band_change.py && python3 film_test.py
```

## Provenance

The files here were copied from the working archive on the author's server. Where they do not match it
byte for byte, the difference is always a removal, never an edit: logs, `cost_logs/`, `.bak` copies,
`archive/` (dated snapshots and the 21 superseded `MixFLinearX*` iterations) and the duplicate
`by_experiment/5_code/` subset were left out of this repository. Every csv, `.py`, `.sh` and `.md` that
is present is the original file.

`exp/exp_basic.py` no longer lists the superseded model names, which is the one file that was trimmed
rather than merely filtered — the dispatcher only routes the 22 modules that remain.

The two datasets that are absent (`PEMS07.csv`, `traffic.csv`, both above GitHub's 100 MB per-file
limit) are described in `by_experiment/8_dataset/DATASETS.md` together with their SHA-256 digests.

`results/results_seedprobe.csv` holds the three-seed reruns of FPTG-V (MixFLinearX8) and iTransformer on Traffic at 96 steps and PEMS-BAY at 336 steps (seeds 2021/2022/2023, same protocol as the main grid). `code/run.py` accepts `--seed` (default 2021) for future multi-seed runs, and its learning-rate default now matches the paper (0.001).

Datasets are not stored in this repository; `by_experiment/8_dataset/DATASETS.md` lists all fourteen benchmarks with size and sha256 for verification.
