set -u
# Sensitivity of the two knobs of MixFLinearX8, traffic first:
#   xv_dim   (token width, default 128) : 64, 256
#   xv_heads (attention heads, default 8): 4, 16
# Two traffic networks (PEMS-BAY, PEMS08) and one further benchmark (Solar) as contrast.
cd /home/project/data/fptg2
PY=/home/vipuser/anaconda3/bin/python
OUT=hp_results.csv
LOG=hp_logs
mkdir -p "$LOG"
[ -f "$OUT" ] || echo "knob,value,dataset,pred_len,mse,mae" > "$OUT"
say () { echo "$(date +%m-%d\ %H:%M) $*" >> hp.log; }

run_one () {   # knob value dataset enc bs horizon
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

while pgrep -f "g[a]te_probe2.sh" > /dev/null; do sleep 180; done
say "HP2_START"
for pl in 48 336; do
  run_one xv_dim 64  PEMS-BAY 325 16 "$pl"
  run_one xv_dim 64  PEMS08   170 16 "$pl"
  run_one xv_dim 256 PEMS-BAY 325 16 "$pl"
  run_one xv_dim 256 PEMS08   170 16 "$pl"
  run_one xv_heads 4  PEMS-BAY 325 16 "$pl"
  run_one xv_heads 4  PEMS08   170 16 "$pl"
  run_one xv_heads 16 PEMS-BAY 325 16 "$pl"
  run_one xv_heads 16 PEMS08   170 16 "$pl"
done
for pl in 48 336; do
  run_one xv_dim 64  solar 137 16 "$pl"
  run_one xv_dim 256 solar 137 16 "$pl"
  run_one xv_heads 4  solar 137 16 "$pl"
  run_one xv_heads 16 solar 137 16 "$pl"
done
say "HP2_DONE"
