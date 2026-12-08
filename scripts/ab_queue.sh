set -u
cd /home/project/data/fptg2
PY=/home/vipuser/anaconda3/bin/python
OUT=results_ab.csv
LOG=ab_logs
[ -f "$OUT" ] || echo "model,dataset,pred_len,mse,mae" > "$OUT"
say () { echo "$(date +%H:%M) $*" >> ab.log; }
have () { grep -q "^$1,$2,$3," "$OUT" 2>/dev/null && return 0; return 1; }

cell () {
  m=$1; d=$2; enc=$3; bs=$4; pl=$5
  have "$m" "$d" "$pl" && return
  avail=$(free -g | awk 'NR==2 {print $7}')
  while [ "$avail" -lt 8 ]; do sleep 120; avail=$(free -g | awk 'NR==2 {print $7}'); done
  say "start $m $d P=$pl"
  $PY -u run.py --task_name long_term_forecast --is_training 1 --root_path ./dataset/ \
    --data_path "$d.csv" --model_id "${d}_${m}_336_${pl}" --model "$m" --data custom --features M \
    --enc_in "$enc" --seq_len 336 --label_len 48 --pred_len "$pl" --hidden_size 256 \
    --train_epochs 15 --batch_size "$bs" --patience 5 --learning_rate 0.001 --des ab --itr 1 \
    > "$LOG/${m}_${d}_${pl}.log" 2>&1
  line=$(grep -o "mse:[0-9.]*, mae:[0-9.]*" "$LOG/${m}_${d}_${pl}.log" | tail -1)
  if [ -n "$line" ]; then
    mse=$(echo "$line" | sed 's/mse:\([0-9.]*\).*/\1/'); mae=$(echo "$line" | sed 's/.*mae:\([0-9.]*\)/\1/')
    echo "$m,$d,$pl,$mse,$mae" >> "$OUT"
    say "done $m $d P=$pl $mse"
  else
    say "FAIL $m $d P=$pl"
  fi
  rm -rf checkpoints test_results 2>/dev/null || true
}

# PEMS-BAY first (the hard case), then PEMS03, then PEMS04 (already ahead: must not regress)
for spec in PEMS-BAY:325:16 PEMS03:358:16 PEMS04:307:16; do
  d=$(echo $spec | cut -d: -f1); enc=$(echo $spec | cut -d: -f2); bs=$(echo $spec | cut -d: -f3)
  for m in MixFLinear MixFLinearX; do
    for pl in 48 96 192 336 720; do cell "$m" "$d" "$enc" "$bs" "$pl"; done
  done
done
say "AB_DONE"
