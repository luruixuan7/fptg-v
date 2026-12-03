# 2_main_general

7 non-traffic benchmarks x 12 models x 5 horizons = 420 runs.

Sources: `../../results/baselines/result_{DLinear,RLinear,GLinear,FITS,MixLinear,PaiFilter}.txt`,
`../../results/baselines/results_eff_{Informer,Autoformer,FEDformer,Pyraformer}.csv`,
`../../results/baselines/results_it_256.csv`, and `../../results/results_v8_nontraffic.csv` (FPTG-V).
All at lookback 336, lr 1e-3, 15 epochs, patience 5.

Rebuilt 2026-11-21 from the raw files because the previous version held only two models.
