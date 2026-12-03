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
