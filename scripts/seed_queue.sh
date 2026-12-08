#!/bin/bash
set -u
cd /home/project/data/fptg2
PY=/home/vipuser/anaconda3/bin/python
OUT=results_seedprobe.csv
LOG=seed_logs
mkdir -p "$LOG"
[ -f "$OUT" ] || echo "model,dataset,pred_len,seed,mse,mae" > "$OUT"

run_one () {
  m=$1; d=$2; enc=$3; bs=$4; pl=$5; sd=$6
  grep -q "^$m,$d,$pl,$sd," "$OUT" 2>/dev/null && return
  avail=$(free -g | awk 'NR==2 {print $7}')
  while [ "$avail" -lt 8 ]; do sleep 120; avail=$(free -g | awk 'NR==2 {print $7}'); done
  echo "$(date +%H:%M) start $m $d P=$pl seed=$sd" >> seed.log
  ./train_locked.sh $PY -u run.py --task_name long_term_forecast --is_training 1 --root_path ./dataset/ \
    --data_path "$d.csv" --model_id "${d}_${m}_336_${pl}_s${sd}" --model "$m" --data custom --features M \
    --enc_in "$enc" --seq_len 336 --label_len 48 --pred_len "$pl" --hidden_size 256 \
    --d_model 256 --d_ff 1024 --e_layers 2 --n_heads 8 --train_epochs 15 --batch_size "$bs" \
    --patience 5 --learning_rate 0.001 --seed "$sd" --des seedprobe --itr 1 \
    > "$LOG/${m}_${d}_${pl}_s${sd}.log" 2>&1
  line=$(grep -o "mse:[0-9.]*, mae:[0-9.]*" "$LOG/${m}_${d}_${pl}_s${sd}.log" | tail -1)
  if [ -n "$line" ]; then
    mse=$(echo "$line" | sed 's/mse:\([0-9.]*\).*/\1/'); mae=$(echo "$line" | sed 's/.*mae:\([0-9.]*\)/\1/')
    echo "$m,$d,$pl,$sd,$mse,$mae" >> "$OUT"
    echo "$(date +%H:%M) done $m $d P=$pl seed=$sd $mse" >> seed.log
  else
    echo "$(date +%H:%M) FAIL $m $d P=$pl seed=$sd" >> seed.log
  fi
  rm -rf checkpoints test_results 2>/dev/null || true
}

run_one MixFLinearX8 traffic 862 8 96 2022
run_one MixFLinearX8 traffic 862 8 96 2023
run_one MixFLinearX8 PEMS-BAY 325 16 336 2022
run_one MixFLinearX8 PEMS-BAY 325 16 336 2023
run_one iTransformer traffic 862 8 96 2022
run_one iTransformer traffic 862 8 96 2023
run_one iTransformer PEMS-BAY 325 16 336 2022
run_one iTransformer PEMS-BAY 325 16 336 2023
echo "ALL_DONE $(date +%H:%M)" >> seed.log
