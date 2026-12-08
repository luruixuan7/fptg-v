#!/bin/bash
set -u
cd /home/project/data/fptg2
PY=/home/vipuser/anaconda3/bin/python
OUT=results_phase_nontraffic.csv
LOG=phase_logs
mkdir -p "$LOG"
[ -f "$OUT" ] || echo "model,dataset,pred_len,mse,mae" > "$OUT"

run_one () {
  d=$1; enc=$2; bs=$3; pl=$4
  grep -q "^MixFLinearAblPhase,$d,$pl," "$OUT" 2>/dev/null && return
  echo "$(date +%H:%M) start $d P=$pl" >> phase.log
  ./train_locked.sh $PY -u run.py --task_name long_term_forecast --is_training 1 --root_path ./dataset/ \
    --data_path "$d.csv" --model_id "${d}_AblPhase_336_${pl}" --model MixFLinearAblPhase --data custom \
    --features M --enc_in "$enc" --seq_len 336 --label_len 48 --pred_len "$pl" --hidden_size 256 \
    --d_model 256 --d_ff 1024 --e_layers 2 --n_heads 8 --train_epochs 15 --batch_size "$bs" \
    --patience 5 --learning_rate 0.001 --des phase --itr 1 > "$LOG/${d}_${pl}.log" 2>&1
  line=$(grep -o "mse:[0-9.]*, mae:[0-9.]*" "$LOG/${d}_${pl}.log" | tail -1)
  if [ -n "$line" ]; then
    mse=$(echo "$line" | sed 's/mse:\([0-9.]*\).*/\1/'); mae=$(echo "$line" | sed 's/.*mae:\([0-9.]*\)/\1/')
    echo "MixFLinearAblPhase,$d,$pl,$mse,$mae" >> "$OUT"
    echo "$(date +%H:%M) done $d P=$pl $mse" >> phase.log
  else
    echo "$(date +%H:%M) FAILED $d P=$pl" >> phase.log
  fi
}

for d in ETTh2 ETTm2 ETTh1; do
  case $d in
    ETTh*) enc=7; bs=32 ;;
    ETTm*) enc=7; bs=32 ;;
  esac
  for pl in 96 336; do
    run_one "$d" "$enc" "$bs" "$pl"
  done
done
echo "ALL_DONE $(date +%H:%M)" >> phase.log
