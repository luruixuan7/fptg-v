set -u
cd /home/project/data/fptg2
PY=/home/vipuser/anaconda3/bin/python
say () { echo "$(date +%m-%d\ %H:%M) $*" >> look.log; }
mkdir -p look_logs
bench () {   # model lookback enc bs
  m=$1; L=$2; enc=$3; bs=$4
  [ "$m" = "Pyraformer" ] && enc=64 2>/dev/null || true
  say "start $m L=$L"
  ./train_locked.sh $PY -u run.py --task_name long_term_forecast --is_training 1 --root_path ./dataset/ \
    --data_path PEMS-BAY.csv --model_id "lb_${m}_${L}" --model "$m" --data custom --features M \
    --enc_in 325 --seq_len "$L" --label_len 48 --pred_len 48 --hidden_size 256 \
    --d_model 256 --d_ff 1024 --e_layers 2 --n_heads 8 \
    --train_epochs 1 --batch_size "$bs" --patience 5 --learning_rate 0.001 --des lb --itr 1 \
    > "look_logs/${m}_${L}.log" 2>&1
  t=$(grep -o "cost time: [0-9.]*" "look_logs/${m}_${L}.log" | tail -1 | sed 's/cost time: //')
  say "done $m L=$L epoch_seconds=$t"
  rm -rf checkpoints test_results 2>/dev/null || true
}
while pgrep -f "s[c]ale_bench.sh" > /dev/null; do sleep 60; done
while pgrep -f "r[u]n.py --task_name" > /dev/null; do sleep 60; done
for m in MixFLinearX8 iTransformer Informer Autoformer FEDformer Pyraformer; do
  for L in 336 672; do bench "$m" "$L" 325 16; done
done
say "LOOK_DONE"
