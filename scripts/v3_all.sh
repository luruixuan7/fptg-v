set -u
cd /home/project/data/fptg2
PY=/home/vipuser/anaconda3/bin/python
OUT=results_v3_all.csv
LOG=v3_logs
mkdir -p "$LOG"
[ -f "$OUT" ] || echo "model,dataset,pred_len,mse,mae" > "$OUT"
say () { echo "$(date +%H:%M) $*" >> v3_all.log; }

have () {
  m=$1; d=$2; pl=$3
  grep -q "^$m,$d,$pl," "$OUT" 2>/dev/null && return 0
  grep -q "^$m,$d,$pl," results_v3.csv 2>/dev/null && return 0   # PEMS-BAY already done
  return 1
}

cell () {
  m=$1; d=$2; enc=$3; bs=$4; pl=$5
  have "$m" "$d" "$pl" && return
  avail=$(free -g | awk 'NR==2 {print $7}')
  while [ "$avail" -lt 8 ]; do sleep 120; avail=$(free -g | awk 'NR==2 {print $7}'); done
  say "start $m $d P=$pl"
  $PY -u run.py --task_name long_term_forecast --is_training 1 --root_path ./dataset/ \
    --data_path "$d.csv" --model_id "${d}_${m}_336_${pl}" --model "$m" --data custom --features M \
    --enc_in "$enc" --seq_len 336 --label_len 48 --pred_len "$pl" --hidden_size 256 \
    --train_epochs 15 --batch_size "$bs" --patience 5 --learning_rate 0.001 --des v3all --itr 1 \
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

# wait for the PEMS-BAY queue to finish so only one trainer ever runs
while pgrep -f "v3_[q]ueue.sh" > /dev/null; do sleep 120; done
while pgrep -f "r[u]n.py --task_name" > /dev/null; do sleep 120; done
say "previous queue idle, starting the rest"

for spec in PEMS03:358:16 PEMS04:307:16 PEMS08:170:16 PEMS07:883:8 Traffic:862:8; do
  d=$(echo $spec | cut -d: -f1); enc=$(echo $spec | cut -d: -f2); bs=$(echo $spec | cut -d: -f3)
  for pl in 48 96 192 336 720; do cell MixFLinearX3 "$d" "$enc" "$bs" "$pl"; done
done
say V3_ALL_DONE
