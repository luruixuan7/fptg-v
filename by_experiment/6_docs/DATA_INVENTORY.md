# Dataset coverage (server fptg2)

| model | PEMS-BAY | PEMS03 | PEMS04 | PEMS07 | PEMS08 | Traffic |
|---|---|---|---|---|---|---|
| MixFLinearX8 | 5/5 | 5/5 | 5/5 | 5/5 | 5/5 | 5/5 |
| DLinear | 5/5 | 5/5 | 5/5 | 5/5 | 5/5 | 5/5 |
| RLinear | 5/5 | 5/5 | 5/5 | 5/5 | 5/5 | 5/5 |
| GLinear | 5/5 | 5/5 | 5/5 | 5/5 | 5/5 | 5/5 |
| FITS | 5/5 | 5/5 | 5/5 | 5/5 | 5/5 | 5/5 |
| MixLinear | 5/5 | 5/5 | 5/5 | 5/5 | 5/5 | 5/5 |
| PaiFilter | 5/5 | 5/5 | 5/5 | 5/5 | 5/5 | 5/5 |
| iTransformer | 5/5 | 5/5 | 5/5 | 5/5 | 5/5 | 5/5 |
| Informer | 5/5 | 5/5 | 5/5 | 5/5 | 5/5 | 5/5 |
| Autoformer | 5/5 | 5/5 | 5/5 | 5/5 | 5/5 | 5/5 |
| FEDformer | 5/5 | 5/5 | 5/5 | 5/5 | 5/5 | 5/5 |
| Pyraformer | 5/5 | 5/5 | 5/5 | 4/5 | 5/5 | 4/5 |

## Cells still missing when this inventory was taken

- `Pyraformer, PEMS07, 720`
- `Pyraformer, Traffic, 720`

Both were filled by `fill_gaps.sh` before the grid was assembled, so `results/main_grid.csv` has all
780 cells: every model covers 13 datasets x 5 horizons, with no gap.
