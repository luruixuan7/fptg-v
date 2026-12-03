# 4_analysis — dataset statistics behind Section III

Every number here is produced by one script, `analysis_dataset_stats.py`, from the
fourteen csv files in `../8_dataset`. Nothing is typed in by hand.

## What is measured

All metrics use the lookback of the experiments, `L = 336`, and non-overlapping windows.

| column | meaning | motivates |
|---|---|---|
| `energy_below_10pct` | share of the window energy that falls in the lowest tenth of the frequency bins, averaged over channels and windows | branch 1: a fixed low-pass cut is wrong when the spectrum is broad |
| `phase_coherence` | circular concentration `|mean(exp(j*dphi))|` of the dominant-bin phase increment between consecutive windows | branch 2: a horizon-step rotation is worth applying when this is near 1 |
| `amp_cv` | per-channel `std/mean` of that dominant amplitude across windows, averaged over channels | branch 2: the rotation fixes the phase, not the magnitude |
| `mean_corr`, `eff_rank`, `ratio` | off-diagonal correlation of the channels, and `exp(entropy)` of the normalised covariance spectrum (ratio divides by the channel count) | branch 3: the low-rank cross-variate projection |
| `low_ratio_mean`, `low_ratio_std` | share of energy below a tenth of the bins over fifteen segments of the first sensor | Table I: how stable a spectrum is over time |
| `low_share_channel_std`, `low_share_channel_range` | standard deviation and full range, across channels, of the per-channel low-frequency share | how far two sensors of one network disagree about where their energy sits |

## Files

| file | content |
|---|---|
| `analysis_dataset_stats.py` | the only producer; numpy + pandas, no other dependency |
| `dataset_analysis.json` | `{dataset: {metric: value}}`, sorted keys |
| `dataset_analysis.csv` | one row per dataset, same numbers |
| `channel_correlation.json` | earlier partial run (traffic channels only), kept for provenance; **superseded** by `dataset_analysis.json` |

## Reproduce

```bash
python3 analysis_dataset_stats.py ../8_dataset -o .
```

Runs in about ten minutes; the expensive part is the 862-channel Traffic and the
883-channel PEMS07. Output is deterministic: no sampling and no random seed.

## Cross-check

The `mean_corr` / `eff_rank` columns of the six traffic datasets reproduce
`channel_correlation.json` exactly (PEMS03 0.838 / 2.75, PEMS-BAY 0.353 / 17.76,
Traffic 0.564 / 11.48, and so on), which is how the pipeline was validated.
