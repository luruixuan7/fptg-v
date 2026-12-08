set -u
# Re-measure the learned fusion weights on the model the paper actually uses (MixFLinearX8).
# Six benchmarks, L=336, P=48, one run each; the trainer prints a GATEDUMP line at the end.
cd /home/project/data/fptg2
PY=/home/vipuser/anaconda3/bin/python
LOG=gate_logs
mkdir -p "$LOG"
say () { echo "$(date +%m-%d\ %H:%M) $*" >> gate.log; }
say "GATE_PROBE_START"

for spec in solar:137:16 ETTh2:7:32 ETTm1:7:32 PEMS-BAY:325:16 PEMS03:358:16 ETTm2:7:32; do
  d=$(echo $spec | cut -d: -f1); enc=$(echo $spec | cut -d: -f2); bs=$(echo $spec | cut -d: -f3)
  dfn=$d
  say "start $d"
  FPTG_DUMP_GATES=1 ./train_locked.sh $PY -u run.py --task_name long_term_forecast --is_training 1 \
    --root_path ./dataset/ --data_path "$dfn.csv" --model_id "gate_${d}" --model MixFLinearX8 --data custom \
    --features M --enc_in "$enc" --seq_len 336 --label_len 48 --pred_len 48 --hidden_size 256 \
    --d_model 256 --d_ff 1024 --e_layers 2 --n_heads 8 \
    --train_epochs 15 --batch_size "$bs" --patience 5 --learning_rate 0.001 --des gate --itr 1 \
    > "$LOG/${d}.log" 2>&1
  line=$(grep "GATEDUMP" "$LOG/${d}.log" | tail -1)
  if [ -n "$line" ]; then
    echo "$line" >> gate_results.txt
    say "done $d"
  else
    say "FAIL $d"
  fi
  rm -rf checkpoints test_results 2>/dev/null || true
done
say "GATE_PROBE_DONE"
