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
