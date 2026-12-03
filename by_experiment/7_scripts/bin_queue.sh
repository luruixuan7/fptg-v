set -u
# Ablation: replace the coupled complex transform with a per-bin mask (coupling switched off,
# parameter count unchanged). Six traffic networks, two horizons, behind the running queues.
cd /home/project/data/fptg2
PY=/home/vipuser/anaconda3/bin/python
OUT=results_ablation.csv
LOG=abl3_logs
mkdir -p "$LOG"
say () { echo "$(date +%m-%d\ %H:%M) $*" >> abl3.log; }

run_one () {   # model dataset enc bs horizon
  m=$1; d=$2; enc=$3; bs=$4; pl=$5
  grep -q "^$m,$d,$pl," "$OUT" 2>/dev/null && return
  avail=$(free -g | awk 'NR==2 {print $7}')
  while [ "$avail" -lt 8 ]; do sleep 120; avail=$(free -g | awk 'NR==2 {print $7}'); done
  say "start $m $d P=$pl"
  ./train_locked.sh $PY -u run.py --task_name long_term_forecast --is_training 1 --root_path ./dataset/ \
    --data_path "$d.csv" --model_id "${d}_${m}_336_${pl}" --model "$m" --data custom --features M \
    --enc_in "$enc" --seq_len 336 --label_len 48 --pred_len "$pl" --hidden_size 256 \
    --d_model 256 --d_ff 1024 --e_layers 2 --n_heads 8 \
    --train_epochs 15 --batch_size "$bs" --patience 5 --learning_rate 0.001 --des abl3 --itr 1 \
    > "$LOG/${m}_${d}_${pl}.log" 2>&1
  line=$(grep -o "mse:[0-9.]*, mae:[0-9.]*" "$LOG/${m}_${d}_${pl}.log" | tail -1)
  if [ -n "$line" ]; then
    mse=$(echo "$line" | sed 's/mse:\([0-9.]*\).*/\1/'); mae=$(echo "$line" | sed 's/.*mae:\([0-9.]*\)/\1/')
    echo "$m,$d,$pl,$mse,$mae" >> "$OUT"; say "done $m $d P=$pl mse=$mse"
  else
    say "FAIL $m $d P=$pl"
  fi
  rm -rf checkpoints test_results 2>/dev/null || true
}

while pgrep -f "a[b]lation_extend.sh" > /dev/null; do sleep 120; done
say "ABLBIN_START"
for spec in PEMS08:170:16 PEMS03:358:16 PEMS04:307:16 PEMS-BAY:325:16 PEMS07:883:8 traffic:862:8; do
  d=$(echo $spec | cut -d: -f1); enc=$(echo $spec | cut -d: -f2); bs=$(echo $spec | cut -d: -f3)
  for pl in 48 336; do run_one MixFLinearAblBin "$d" "$enc" "$bs" "$pl"; done
done
say "ABLBIN_DONE"
