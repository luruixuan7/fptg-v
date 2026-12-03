set -u
cd /home/project/data/fptg2
PY=/home/vipuser/anaconda3/bin/python
say () { echo "$(date +%m-%d\ %H:%M) $*" >> chain2.log; }

wait_idle () {
  while pgrep -f "v3_[a]ll.sh" > /dev/null; do sleep 120; done
  while pgrep -f "r[u]n.py --task_name" > /dev/null; do sleep 120; done
}

run_one () {   # model dataset enc bs pl outfile logdir
  m=$1; d=$2; enc=$3; bs=$4; pl=$5; out=$6; log=$7
  avail=$(free -g | awk 'NR==2 {print $7}')
  while [ "$avail" -lt 8 ]; do sleep 120; avail=$(free -g | awk 'NR==2 {print $7}'); done
  say "start $m $d P=$pl"
  $PY -u run.py --task_name long_term_forecast --is_training 1 --root_path ./dataset/ \
    --data_path "$d.csv" --model_id "${d}_${m}_336_${pl}" --model "$m" --data custom --features M \
    --enc_in "$enc" --seq_len 336 --label_len 48 --pred_len "$pl" --hidden_size 256 \
    --d_model 256 --d_ff 1024 --e_layers 2 --n_heads 8 \
    --train_epochs 15 --batch_size "$bs" --patience 5 --learning_rate 0.001 --des c2 --itr 1 \
    > "$log/${m}_${d}_${pl}.log" 2>&1
  line=$(grep -o "mse:[0-9.]*, mae:[0-9.]*" "$log/${m}_${d}_${pl}.log" | tail -1)
  if [ -n "$line" ]; then
    mse=$(echo "$line" | sed 's/mse:\([0-9.]*\).*/\1/'); mae=$(echo "$line" | sed 's/.*mae:\([0-9.]*\)/\1/')
    echo "$m,$d,$pl,$mse,$mae" >> "$out"
    say "done $m $d P=$pl $mse"
  else
    say "FAIL $m $d P=$pl"
  fi
  rm -rf checkpoints test_results 2>/dev/null || true
}

mkdir -p c2_logs
say "chain2 waiting for v3_all"
wait_idle
say "v3_all finished, starting v4"

# ---- phase 1: v4 on all six traffic benchmarks
OUT4=results_v4.csv
[ -f "$OUT4" ] || echo "model,dataset,pred_len,mse,mae" > "$OUT4"
for spec in PEMS-BAY:325:16 PEMS03:358:16 PEMS04:307:16 PEMS08:170:16 PEMS07:883:8 Traffic:862:8; do
  d=$(echo $spec | cut -d: -f1); enc=$(echo $spec | cut -d: -f2); bs=$(echo $spec | cut -d: -f3)
  for pl in 48 96 192 336 720; do
    grep -q "^MixFLinearX4,$d,$pl," "$OUT4" 2>/dev/null || run_one MixFLinearX4 "$d" "$enc" "$bs" "$pl" "$OUT4" c2_logs
  done
done
say "v4 phase done"

# ---- phase 2: quick smoke of the linear / frequency baselines on PEMS04 (1 epoch)
say "smoke-testing baseline models"
OK=""
for m in DLinear RLinear FITS FreTS MixLinear PaiFilter TexFilter; do
  $PY -u run.py --task_name long_term_forecast --is_training 1 --root_path ./dataset/ \
    --data_path PEMS04.csv --model_id smoke_$m --model "$m" --data custom --features M \
    --enc_in 307 --seq_len 336 --label_len 48 --pred_len 48 --hidden_size 256 \
    --d_model 256 --d_ff 1024 --e_layers 2 --n_heads 8 \
    --train_epochs 1 --batch_size 16 --patience 5 --learning_rate 0.001 --des smoke --itr 1 \
    > c2_logs/smoke_$m.log 2>&1
  if grep -q "mse:" c2_logs/smoke_$m.log; then OK="$OK $m"; say "smoke OK $m"; else say "smoke SKIP $m"; fi
  rm -rf checkpoints test_results 2>/dev/null || true
done
say "usable baselines:$OK"

# ---- phase 3: those baselines on all six traffic benchmarks
OUTB=results_base_traffic.csv
[ -f "$OUTB" ] || echo "model,dataset,pred_len,mse,mae" > "$OUTB"
for m in $OK; do
  for spec in PEMS-BAY:325:16 PEMS03:358:16 PEMS04:307:16 PEMS08:170:16 PEMS07:883:8 Traffic:862:8; do
    d=$(echo $spec | cut -d: -f1); enc=$(echo $spec | cut -d: -f2); bs=$(echo $spec | cut -d: -f3)
    for pl in 48 96 192 336 720; do
      grep -q "^$m,$d,$pl," "$OUTB" 2>/dev/null || run_one "$m" "$d" "$enc" "$bs" "$pl" "$OUTB" c2_logs
    done
  done
done

# ---- phase 4: iTransformer on PEMS07 (the only missing cell of the main baseline)
for pl in 48 96 192 336 720; do
  grep -q "^iTransformer,PEMS07,$pl," results_it_pems07.csv 2>/dev/null || \
    run_one iTransformer PEMS07 883 8 "$pl" results_it_pems07.csv c2_logs
done
say "CHAIN2_DONE"
