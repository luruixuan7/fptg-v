set -u
cd /home/project/data/fptg2
PY=/home/vipuser/anaconda3/bin/python
say () { echo "$(date +%m-%d\ %H:%M) $*" >> cost.log; }
# wait for the first batch, then benchmark the remaining transformer baselines
while pgrep -f "c[o]st_bench.sh" > /dev/null; do sleep 60; done
while pgrep -f "r[u]n.py --task_name" > /dev/null; do sleep 60; done
for m in Pyraformer PatchTST; do
  say "bench $m"
  ./train_locked.sh $PY -u run.py --task_name long_term_forecast --is_training 1 --root_path ./dataset/ \
    --data_path PEMS-BAY.csv --model_id "bench_${m}" --model "$m" --data custom --features M \
    --enc_in 325 --seq_len 336 --label_len 48 --pred_len 48 --hidden_size 256 \
    --d_model 256 --d_ff 1024 --e_layers 2 --n_heads 8 \
    --train_epochs 1 --batch_size 16 --patience 5 --learning_rate 0.001 --des bench --itr 1 \
    > "cost_logs/${m}.log" 2>&1
  t=$(grep -o "cost time: [0-9.]*" "cost_logs/${m}.log" | tail -1 | sed 's/cost time: //')
  say "done $m epoch_seconds=$t"
  rm -rf checkpoints test_results 2>/dev/null || true
done
say "BENCH2_DONE"
