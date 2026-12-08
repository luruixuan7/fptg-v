set -u
# Sensitivity of the two knobs the proposed model actually has, measured on MixFLinearX8:
#   d_xv   (token width of the cross-variate branch, default 128)
#   heads  (attention heads of the cross-variate branch, default 8)
# Three benchmarks, two horizons, four off-default settings.
cd /home/project/data/fptg2
PY=/home/vipuser/anaconda3/bin/python
OUT=hp_results.csv
LOG=hp_logs
mkdir -p "$LOG"
[ -f "$OUT" ] || echo "knob,value,dataset,pred_len,mse,mae" > "$OUT"
say () { echo "$(date +%m-%d\ %H:%M) $*" >> hp.log; }

run_one () {   # knob value dataset enc bs pl
  knob=$1; val=$2; d=$3; enc=$4; bs=$5; pl=$6
  grep -q "^$knob,$val,$d,$pl," "$OUT" 2>/dev/null && return
  avail=$(free -g | awk 'NR==2 {print $7}')
  while [ "$avail" -lt 8 ]; do sleep 120; avail=$(free -g | awk 'NR==2 {print $7}'); done
  say "start $knob=$val $d P=$pl"
  extra=""
  [ "$knob" = "xv_dim" ]   && extra="--xv_dim $val"
  [ "$knob" = "xv_heads" ] && extra="--xv_heads $val"
  ./train_locked.sh $PY -u run.py --task_name long_term_forecast --is_training 1 --root_path ./dataset/ \
    --data_path "$d.csv" --model_id "${d}_${knob}${val}_${pl}" --model MixFLinearX8 --data custom --features M \
    --enc_in "$enc" --seq_len 336 --label_len 48 --pred_len "$pl" --hidden_size 256 \
    --d_model 256 --d_ff 1024 --e_layers 2 --n_heads 8 $extra \
    --train_epochs 15 --batch_size "$bs" --patience 5 --learning_rate 0.001 --des hp --itr 1 \
    > "$LOG/${knob}${val}_${d}_${pl}.log" 2>&1
  line=$(grep -o "mse:[0-9.]*, mae:[0-9.]*" "$LOG/${knob}${val}_${d}_${pl}.log" | tail -1)
  if [ -n "$line" ]; then
    mse=$(echo "$line" | sed 's/mse:\([0-9.]*\).*/\1/'); mae=$(echo "$line" | sed 's/.*mae:\([0-9.]*\)/\1/')
    echo "$knob,$val,$d,$pl,$mse,$mae" >> "$OUT"; say "done $knob=$val $d P=$pl"
  else
    say "FAIL $knob=$val $d P=$pl"
  fi
  rm -rf checkpoints test_results 2>/dev/null || true
}

while pgrep -f "g[a]te_probe.sh" > /dev/null; do sleep 180; done
say "HP_START"
for spec in PEMS-BAY:325:16 Solar:137:16 ETTh2:7:32; do
  d=$(echo $spec | cut -d: -f1); enc=$(echo $spec | cut -d: -f2); bs=$(echo $spec | cut -d: -f3)
  for pl in 48 336; do
    run_one xv_dim 64  "$d" "$enc" "$bs" "$pl"
    run_one xv_dim 256 "$d" "$enc" "$bs" "$pl"
    run_one xv_heads 4  "$d" "$enc" "$bs" "$pl"
    run_one xv_heads 16 "$d" "$enc" "$bs" "$pl"
  done
done
say "HP_DONE"
