set -e
cd /home/project/data/fptg2
ORG=organized

# ---- 3_ablation: the current 84-row table (72 branch removals + 12 per-bin) ----
cp results_ablation.csv $ORG/3_ablation/ablation_results.csv

# ---- 9_lookback: the lookback sweep ----
mkdir -p $ORG/9_lookback/logs
cp lookback_results.csv $ORG/9_lookback/lookback_results.csv
cp look2.log $ORG/9_lookback/logs/lookback_sweep.log 2>/dev/null || true

# ---- 5_code: the launcher change that registers the per-bin variant ----
cp exp/exp_basic.py $ORG/5_code/exp_basic.py
cp models/MixFLinearAblBin.py $ORG/5_code/MixFLinearAblBin.py

# ---- logs of the two ablation batches ----
mkdir -p $ORG/3_ablation/logs
cp abl2.log $ORG/3_ablation/logs/ablation_extend.log 2>/dev/null || true
cp abl3.log $ORG/3_ablation/logs/ablation_perbin.log 2>/dev/null || true

# ---- cost benchmark logs (used by Table III) ----
mkdir -p $ORG/6_docs/cost_logs
for m in MixFLinearX8 iTransformer Informer Autoformer FEDformer Pyraformer PatchTST; do
  cp cost_logs/$m.log $ORG/6_docs/cost_logs/ 2>/dev/null || true
done

# ---- per-epoch parameter counts used in the paper ----
grep -h "params:" cost_logs/*.log > $ORG/6_docs/cost_logs/params.txt 2>/dev/null || true

echo "organized updated:"
find $ORG -type f | wc -l
du -sh $ORG
