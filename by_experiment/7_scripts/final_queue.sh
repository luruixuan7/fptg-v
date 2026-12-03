set -u
cd /home/project/data/fptg2
PY=/home/vipuser/anaconda3/bin/python
say () { echo "$(date +%m-%d\ %H:%M) $*" >> final.log; }
mkdir -p f_logs

run_one () {   # model dataset enc bs pl outfile
  m=$1; d=$2; enc=$3; bs=$4; pl=$5; out=$6
  grep -q "^$m,$d,$pl," "$out" 2>/dev/null && return
  avail=$(free -g | awk 'NR==2 {print $7}')
  while [ "$avail" -lt 8 ]; do sleep 120; avail=$(free -g | awk 'NR==2 {print $7}'); done
  say "start $m $d P=$pl"
  $PY -u run.py --task_name long_term_forecast --is_training 1 --root_path ./dataset/ \
    --data_path "$d.csv" --model_id "${d}_${m}_336_${pl}" --model "$m" --data custom --features M \
    --enc_in "$enc" --seq_len 336 --label_len 48 --pred_len "$pl" --hidden_size 256 \
    --d_model 256 --d_ff 1024 --e_layers 2 --n_heads 8 \
    --train_epochs 15 --batch_size "$bs" --patience 5 --learning_rate 0.001 --des fin --itr 1 \
    > "f_logs/${m}_${d}_${pl}.log" 2>&1
  line=$(grep -o "mse:[0-9.]*, mae:[0-9.]*" "f_logs/${m}_${d}_${pl}.log" | tail -1)
  if [ -n "$line" ]; then
    mse=$(echo "$line" | sed 's/mse:\([0-9.]*\).*/\1/'); mae=$(echo "$line" | sed 's/.*mae:\([0-9.]*\)/\1/')
    echo "$m,$d,$pl,$mse,$mae" >> "$out"
    say "done $m $d P=$pl $mse"
  else
    say "FAIL $m $d P=$pl"
  fi
  rm -rf checkpoints test_results 2>/dev/null || true
}

# phase 1: smoke-test the linear / frequency baselines once, keep the ones that run
say "phase1 smoke"
OK=""
for m in DLinear RLinear FITS FreTS MixLinear PaiFilter TexFilter PatchTST; do
  $PY -u run.py --task_name long_term_forecast --is_training 1 --root_path ./dataset/ \
    --data_path PEMS04.csv --model_id smoke_$m --model "$m" --data custom --features M \
    --enc_in 307 --seq_len 336 --label_len 48 --pred_len 48 --hidden_size 256 \
    --d_model 256 --d_ff 1024 --e_layers 2 --n_heads 8 \
    --train_epochs 1 --batch_size 16 --patience 5 --learning_rate 0.001 --des smoke --itr 1 \
    > f_logs/smoke_$m.log 2>&1
  if grep -q "mse:" f_logs/smoke_$m.log; then OK="$OK $m"; say "smoke OK $m"; else say "smoke SKIP $m"; fi
  rm -rf checkpoints test_results 2>/dev/null || true
done
say "usable:$OK"

# phase 2: baselines on the five screening benchmarks
OUTB=results_base_traffic.csv
[ -f "$OUTB" ] || echo "model,dataset,pred_len,mse,mae" > "$OUTB"
for m in $OK; do
  for spec in PEMS-BAY:325:16 PEMS03:358:16 PEMS04:307:16 PEMS08:170:16 Traffic:862:8; do
    d=$(echo $spec | cut -d: -f1); enc=$(echo $spec | cut -d: -f2); bs=$(echo $spec | cut -d: -f3)
    for pl in 48 96 192 336 720; do run_one "$m" "$d" "$enc" "$bs" "$pl" "$OUTB"; done
  done
done

# phase 3: finish the v3 cells that were never run (Traffic, PEMS07) plus the one missing PEMS08 cell
OUT3=results_v3_extra.csv
[ -f "$OUT3" ] || echo "model,dataset,pred_len,mse,mae" > "$OUT3"
for spec in Traffic:862:8 PEMS07:883:8 PEMS08:170:16; do
  d=$(echo $spec | cut -d: -f1); enc=$(echo $spec | cut -d: -f2); bs=$(echo $spec | cut -d: -f3)
  for pl in 48 96 192 336 720; do run_one MixFLinearX3 "$d" "$enc" "$bs" "$pl" "$OUT3"; done
done

# phase 4: iTransformer on PEMS07
OUTI=results_it_pems07.csv
[ -f "$OUTI" ] || echo "model,dataset,pred_len,mse,mae" > "$OUTI"
for pl in 48 96 192 336 720; do run_one iTransformer PEMS07 883 8 "$pl" "$OUTI"; done

say "FINAL_DONE"
