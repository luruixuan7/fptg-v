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
