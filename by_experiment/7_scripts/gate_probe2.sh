set -u
# Gate probe, traffic first: four traffic networks, then two non-traffic comparators.
# Runs already recorded in gate_results.txt are skipped.
cd /home/project/data/fptg2
PY=/home/vipuser/anaconda3/bin/python
LOG=gate_logs
mkdir -p "$LOG"
say () { echo "$(date +%m-%d\ %H:%M) $*" >> gate.log; }

done_yet () { grep -q "MixFLinearX8 $1.csv" gate_results.txt 2>/dev/null; }

say "GATE_PROBE2_START"
for spec in Traffic:862:8 PEMS-BAY:325:16 PEMS03:358:16 PEMS08:170:16 Solar:137:16 ETTh2:7:32; do
  d=$(echo $spec | cut -d: -f1); enc=$(echo $spec | cut -d: -f2); bs=$(echo $spec | cut -d: -f3)
  dfn=$(echo "$d" | tr 'A-Z' 'a-z'); [ "$d" = "PEMS-BAY" ] && dfn=PEMS-BAY
  [ "$d" = "PEMS03" ] && dfn=PEMS03; [ "$d" = "PEMS08" ] && dfn=PEMS08
  [ "$d" = "Solar" ] && dfn=solar; [ "$d" = "ETTh2" ] && dfn=ETTh2
  done_yet "$dfn" && { say "skip $d"; continue; }
  avail=$(free -g | awk 'NR==2 {print $7}')
  while [ "$avail" -lt 8 ]; do sleep 120; avail=$(free -g | awk 'NR==2 {print $7}'); done
  say "start $d"
  FPTG_DUMP_GATES=1 ./train_locked.sh $PY -u run.py --task_name long_term_forecast --is_training 1 \
    --root_path ./dataset/ --data_path "$dfn.csv" --model_id "gate_${d}" --model MixFLinearX8 --data custom \
    --features M --enc_in "$enc" --seq_len 336 --label_len 48 --pred_len 48 --hidden_size 256 \
    --d_model 256 --d_ff 1024 --e_layers 2 --n_heads 8 \
    --train_epochs 15 --batch_size "$bs" --patience 5 --learning_rate 0.001 --des gate --itr 1 \
    > "$LOG/${d}.log" 2>&1
  line=$(grep "GATEDUMP" "$LOG/${d}.log" | tail -1)
  if [ -n "$line" ]; then echo "$line" >> gate_results.txt; say "done $d"; else say "FAIL $d"; fi
  rm -rf checkpoints test_results 2>/dev/null || true
done
say "GATE_PROBE2_DONE"
