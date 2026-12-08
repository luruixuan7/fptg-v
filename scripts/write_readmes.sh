set -e
cd /home/project/data/fptg2/organized

cat > 9_lookback/README.md <<'EOF'
# Lookback sweep

66 runs, same protocol as the main grid apart from the lookback itself
(lr 1e-3, 15 epochs, patience 5, d_model 256, two layers).

| block | models | datasets | horizons | lookbacks |
|---|---|---|---|---|
| A | 7 | PEMS08 | 720, 96 | 96, 336, 672 |
| B | 4 | PEMS04 | 720 | 96, 336, 672 |
| C | 4 | Traffic | 720 | 96, 336, 672 |

`lookback_results.csv` columns: model, dataset, seq_len, pred_len, mse, mae.
`logs/lookback_sweep.log` is the queue log.

The L=336 rows reproduce the main grid exactly in the 15 cells that overlap
(0.0% difference), which is the check that this block is comparable to the
rest of the paper. Used in Section IV-B (Table VIII) and in the third
contribution.
EOF

cat > 3_ablation/README.md <<'EOF'
# Ablation

`ablation_results.csv` holds 84 rows, all on the six traffic networks at
P = 48 and P = 336:

* 72 rows -- one branch removed at a time (XV, Freq, Temp, FiLM, Phase, Head);
  queue log in `logs/ablation_extend.log`.
* 12 rows -- `MixFLinearAblBin`, the coupled complex transform replaced by a
  per-bin mask at identical parameter count; queue log in
  `logs/ablation_perbin.log`.

Columns: model, dataset, pred_len, mse, mae. Deltas in Table XI of the paper
are computed against the FPTG-V rows of `../4_analysis/../../results` /
`1_main_traffic` at the same dataset and horizon.
EOF

cat > 6_docs/EXPERIMENTS.md <<'EOF'
# Experiment inventory

| block | file | runs | where it appears |
|---|---|---|---|
| main grid | `../1_main_traffic/traffic_results.csv`, `../2_main_general/general_results.csv` | 780 cells (12 models x 13 datasets x 5 horizons) | Tables V-IX |
| ablation | `../3_ablation/ablation_results.csv` | 84 | Table XI, contributions 2-3 |
| lookback | `../9_lookback/lookback_results.csv` | 66 | Table VIII |
| cost | `../6_docs/cost_logs/` | 7 models, one epoch each | Table III |
| dataset analysis | `../4_analysis/dataset_analysis.json` | 14 datasets x 10 metrics | Figures 2-4, Tables I-II |

Every run used the same trainer: `../5_code/run.py`, models in `../5_code/`,
queues in `../7_scripts/`, one training lock at a time (`train_locked.sh`).
The datasets are under `../8_dataset/` and are not mirrored to the paper
repository because of their size.
EOF

echo "readmes written"
ls 9_lookback 3_ablation 6_docs
