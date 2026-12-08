set -u
cd /home/project/data/fptg2
PY=/home/vipuser/anaconda3/bin/python
say () { echo "$(date +%m-%d\ %H:%M) $*" >> focus.log; }
mkdir -p focus_logs

run_one () {
  m=$1; d=$2; enc=$3; bs=$4; pl=$5; out=$6
  grep -q "^$m,$d,$pl," "$out" 2>/dev/null && return
  avail=$(free -g | awk 'NR==2 {print $7}')
  while [ "$avail" -lt 8 ]; do sleep 120; avail=$(free -g | awk 'NR==2 {print $7}'); done
  say "start $m $d P=$pl"
  ./train_locked.sh $PY -u run.py --task_name long_term_forecast --is_training 1 --root_path ./dataset/ \
    --data_path "$d.csv" --model_id "${d}_${m}_336_${pl}" --model "$m" --data custom --features M \
    --enc_in "$enc" --seq_len 336 --label_len 48 --pred_len "$pl" --hidden_size 256 \
    --d_model 256 --d_ff 1024 --e_layers 2 --n_heads 8 \
    --train_epochs 15 --batch_size "$bs" --patience 5 --learning_rate 0.001 --des foc --itr 1 \
    > "focus_logs/${m}_${d}_${pl}.log" 2>&1
  line=$(grep -o "mse:[0-9.]*, mae:[0-9.]*" "focus_logs/${m}_${d}_${pl}.log" | tail -1)
  if [ -n "$line" ]; then
    mse=$(echo "$line" | sed 's/mse:\([0-9.]*\).*/\1/'); mae=$(echo "$line" | sed 's/.*mae:\([0-9.]*\)/\1/')
    echo "$m,$d,$pl,$mse,$mae" >> "$out"
    say "done $m $d P=$pl $mse"
  else
    say "FAIL $m $d P=$pl"
  fi
  rm -rf checkpoints test_results 2>/dev/null || true
}

# 1) iTransformer on PEMS07 so the last traffic dataset also has a reference
OUTI=results_it_pems07.csv
[ -f "$OUTI" ] || echo "model,dataset,pred_len,mse,mae" > "$OUTI"
for pl in 48 96 192 336 720; do run_one iTransformer PEMS07 883 8 "$pl" "$OUTI"; done
say "itransformer PEMS07 done"

# 2) then the new model on the five benchmarks
bash screen.sh MixFLinearX8 >> focus_out.log 2>&1
say "FOCUS_DONE"
