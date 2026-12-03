set -u
cd /home/project/data/fptg2
# Fixed screening protocol: a new model is judged on the five traffic benchmarks that iTransformer already covers.
PY=/home/vipuser/anaconda3/bin/python
M=${1:?model name required}
OUT=results_screen_${M}.csv
LOG=screen_logs
mkdir -p "$LOG"
[ -f "$OUT" ] || echo "model,dataset,pred_len,mse,mae" > "$OUT"
say () { echo "$(date +%m-%d\ %H:%M) $*" >> screen.log; }

cell () {
  d=$1; enc=$2; bs=$3; pl=$4
  grep -q "^$M,$d,$pl," "$OUT" 2>/dev/null && return
  avail=$(free -g | awk 'NR==2 {print $7}')
  while [ "$avail" -lt 8 ]; do sleep 120; avail=$(free -g | awk 'NR==2 {print $7}'); done
  say "start $M $d P=$pl"
  ./train_locked.sh $PY -u run.py --task_name long_term_forecast --is_training 1 --root_path ./dataset/ \
    --data_path "$d.csv" --model_id "${d}_${M}_336_${pl}" --model "$M" --data custom --features M \
    --enc_in "$enc" --seq_len 336 --label_len 48 --pred_len "$pl" --hidden_size 256 \
    --d_model 256 --d_ff 1024 --e_layers 2 --n_heads 8 \
    --train_epochs 15 --batch_size "$bs" --patience 5 --learning_rate 0.001 --des scr --itr 1 \
    > "$LOG/${M}_${d}_${pl}.log" 2>&1
  line=$(grep -o "mse:[0-9.]*, mae:[0-9.]*" "$LOG/${M}_${d}_${pl}.log" | tail -1)
  if [ -n "$line" ]; then
    mse=$(echo "$line" | sed 's/mse:\([0-9.]*\).*/\1/'); mae=$(echo "$line" | sed 's/.*mae:\([0-9.]*\)/\1/')
    echo "$M,$d,$pl,$mse,$mae" >> "$OUT"
    say "done $M $d P=$pl $mse"
  else
    say "FAIL $M $d P=$pl"
  fi
  rm -rf checkpoints test_results 2>/dev/null || true
}

for spec in PEMS-BAY:325:16 PEMS03:358:16 PEMS04:307:16 PEMS08:170:16 Traffic:862:8; do
  d=$(echo $spec | cut -d: -f1); enc=$(echo $spec | cut -d: -f2); bs=$(echo $spec | cut -d: -f3)
  for pl in 48 96 192 336 720; do cell "$d" "$enc" "$bs" "$pl"; done
done
say "SCREEN_DONE $M"
