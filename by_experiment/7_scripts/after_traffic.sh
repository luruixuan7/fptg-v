set -u
cd /home/project/data/fptg2
PY=/home/vipuser/anaconda3/bin/python
say () { echo "$(date +%m-%d\ %H:%M) $*" >> after.log; }
mkdir -p after_logs

run_one () {
  m=$1; d=$2; enc=$3; bs=$4; pl=$5; out=$6
  grep -q "^$m,$d,$pl," "$out" 2>/dev/null && return
  grep -q "^$m,$d,$pl," results_screen_MixFLinearX8.csv 2>/dev/null && return
  avail=$(free -g | awk 'NR==2 {print $7}')
  while [ "$avail" -lt 8 ]; do sleep 120; avail=$(free -g | awk 'NR==2 {print $7}'); done
  say "start $m $d P=$pl"
  ./train_locked.sh $PY -u run.py --task_name long_term_forecast --is_training 1 --root_path ./dataset/ \
    --data_path "$d.csv" --model_id "${d}_${m}_336_${pl}" --model "$m" --data custom --features M \
    --enc_in "$enc" --seq_len 336 --label_len 48 --pred_len "$pl" --hidden_size 256 \
    --d_model 256 --d_ff 1024 --e_layers 2 --n_heads 8 \
    --train_epochs 15 --batch_size "$bs" --patience 5 --learning_rate 0.001 --des aft --itr 1 \
    > "after_logs/${m}_${d}_${pl}.log" 2>&1
  line=$(grep -o "mse:[0-9.]*, mae:[0-9.]*" "after_logs/${m}_${d}_${pl}.log" | tail -1)
  if [ -n "$line" ]; then
    mse=$(echo "$line" | sed 's/mse:\([0-9.]*\).*/\1/'); mae=$(echo "$line" | sed 's/.*mae:\([0-9.]*\)/\1/')
    echo "$m,$d,$pl,$mse,$mae" >> "$out"
    say "done $m $d P=$pl $mse"
  else
    say "FAIL $m $d P=$pl"
  fi
  rm -rf checkpoints test_results 2>/dev/null || true
}

# wait for the Traffic fix to finish
while pgrep -f "t[r]affic_fix.sh" > /dev/null; do sleep 120; done
while pgrep -f "r[u]n.py --task_name" > /dev/null; do sleep 60; done
say "traffic finished, starting PEMS07"

# 6th traffic dataset: PEMS07 (iTransformer reference already exists)
for pl in 48 96 192 336 720; do run_one MixFLinearX8 PEMS07 883 8 "$pl" results_screen_MixFLinearX8.csv; done
say "PEMS07 done"

# no-regression check on the non-traffic datasets that the paper already reports
OUT=results_v8_nontraffic.csv
[ -f "$OUT" ] || echo "model,dataset,pred_len,mse,mae" > "$OUT"
for spec in ETTh1:7:32 ETTh2:7:32 ETTm1:7:32 ETTm2:7:32 exchange_rate:8:32 weather:21:32 solar:137:16 electricity:321:16; do
  d=$(echo $spec | cut -d: -f1); enc=$(echo $spec | cut -d: -f2); bs=$(echo $spec | cut -d: -f3)
  for pl in 48 96 192 336 720; do run_one MixFLinearX8 "$d" "$enc" "$bs" "$pl" "$OUT"; done
done
say "AFTER_DONE"
