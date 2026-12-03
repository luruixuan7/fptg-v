# Where the numbers come from

Every file in this folder is now a byte-exact copy of the server original,
pulled 2026-11-21 from:

| file | server path |
|---|---|
| `result_DLinear.txt` | `/home/project/mixf1/result_DLinear.txt` |
| `result_RLinear.txt` | `/home/project/mixf1/result_RLinear.txt` |
| `result_GLinear.txt` | `/home/project/mixf1/result_GLinear.txt` |
| `result_FITS.txt` | `/home/project/mixf1/result_FITS.txt` |
| `result_MixLinear.txt` | `/home/project/mixf1/result_MixLinear.txt` |
| `result_PaiFilter.txt` | `/home/project/mixf1/result_PaiFilter.txt` |
| `results_eff_Informer.csv` | `/home/project/mixf1/tsf_baselines/results_eff_Informer.csv` |
| `results_eff_Autoformer.csv` | `/home/project/mixf1/tsf_baselines/results_eff_Autoformer.csv` |
| `results_eff_FEDformer.csv` | `/home/project/mixf1/tsf_baselines/results_eff_FEDformer.csv` |
| `results_eff_Pyraformer.csv` | `/home/project/mixf1/tsf_baselines/results_eff_Pyraformer.csv` |
| `results_it_256.csv` | `/home/project/mixf1/tsf_baselines/results_it_256.csv` |
| `results_master.csv` | `/home/project/data/fptg2/results_master.csv` |
| `results_v8_nontraffic.csv` | `/home/project/data/fptg2/results_v8_nontraffic.csv` |
| `results_ablation.csv` | `/home/project/data/fptg2/results_ablation.csv` |
| `traffic_results.csv` | `/home/project/data/fptg2/organized/1_main_traffic/traffic_results.csv` |

`main_grid.csv` is derived from those copies only: 12 models x 13 benchmarks x 5 horizons
= 780 cells, no missing entry. Win counts and averages in the paper are computed from it.

Earlier copies in this folder carried two problems, both fixed here:
  * `results_master.csv` was missing 12 iTransformer rows (PEMS04, PEMS08);
  * `2_main_general/general_results.csv` held only two models (70 rows) instead of twelve (420).

## Derived

| local | server | how |
|---|---|---|
| main_grid.csv | main_grid.csv (fptg2 root) | built only from the copies above: 12 models x 13 benchmarks x 5 horizons = 780 cells, no missing entry |
| aselines/ | mixf1/result_*.txt, mixf1/tsf_baselines/results_*.csv | byte-exact copies |

## Verification (2026-11-21)

work/final_sync_report.py compares the whole of project2 with the server:

    identical: 80   problems: 0

work/check_sync_all.py restricted to the mirror tree reports 65 of 65 files identical.

## July 2026 additions: the two sensitivity experiments

Both were run on the model the paper reports (MixFLinearX8, md5 b65ec4c9caa79c316403e0afcf64fef)
with the same protocol as the main grid, so each cell is directly comparable to main_grid.csv.

| file | server path | what it is |
|---|---|---|
| gate_results.txt | /home/project/data/fptg2/gate_results.txt | learned gates of six trained models, printed by the trainer when FPTG_DUMP_GATES is set |
| hp_results.csv | /home/project/data/fptg2/hp_results.csv | 24 cells of the two knobs (xv_dim 64/256, xv_heads 4/16), PEMS-BAY, PEMS08 and Solar at P=48 and 336 |

The trainer patch that emits the gate line lives in y_experiment/5_code/exp_long_term_forecasting.py;
the queue scripts are y_experiment/7_scripts/gate_probe2.sh and hp_queue2.sh, and their run logs are
y_experiment/3_ablation/gate_probe.log and hp_sweep.log.

One caveat worth recording: the g_time figure printed by that patch applies a sigmoid, whereas the
model combines the three heads with a softmax. Only the four sigmoid gates (g_freq, phase_weight,
_gate_r, _gate_i) are reported in the paper; the head gate is not.
