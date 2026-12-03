set -u
# Lookback sweep: does a longer input window hurt the transformers more than FPTG-V?
# Same protocol as the main grid (lr 1e-3, 15 epochs, patience 5, d_model 256, 2 layers, 8 heads).
cd /home/project/data/fptg2
PY=/home/vipuser/anaconda3/bin/python
OUT=lookback_results.csv
mkdir -p look2_logs

say () { echo "$(date +%m-%d\ %H:%M) $*" >> look2.log; }
[ -f "$OUT" ] || echo "model,dataset,seq_len,pred_len,mse,mae" > "$OUT"

run_one () {   # model dataset_file enc bs L P
  m=$1; d=$2; enc=$3; bs=$4; L=$5; P=$6
  grep -q "^$m,$d,$L,$P," "$OUT" 2>/dev/null && return
  avail=$(free -g | awk 'NR==2 {print $7}')
  while [ "$avail" -lt 8 ]; do sleep 120; avail=$(free -g | awk 'NR==2 {print $7}'); done
  say "start $m $d L=$L P=$P"
  ./train_locked.sh $PY -u run.py --task_name long_term_forecast --is_training 1 --root_path ./dataset/ \
    --data_path "$d.csv" --model_id "${d}_${m}_${L}_${P}" --model "$m" --data custom --features M \
    --enc_in "$enc" --seq_len "$L" --label_len 48 --pred_len "$P" --hidden_size 256 \
    --d_model 256 --d_ff 1024 --e_layers 2 --n_heads 8 \
    --train_epochs 15 --batch_size "$bs" --patience 5 --learning_rate 0.001 --des lbs --itr 1 \
    > "look2_logs/${m}_${d}_${L}_${P}.log" 2>&1
  line=$(grep -o "mse:[0-9.]*, mae:[0-9.]*" "look2_logs/${m}_${d}_${L}_${P}.log" | tail -1)
  if [ -n "$line" ]; then
    mse=$(echo "$line" | sed 's/mse:\([0-9.]*\).*/\1/')
    mae=$(echo "$line" | sed 's/.*mae:\([0-9.]*\)/\1/')
    echo "$m,$d,$L,$P,$mse,$mae" >> "$OUT"
    say "done $m $d L=$L P=$P mse=$mse"
  else
    say "FAIL $m $d L=$L P=$P"
  fi
  rm -rf checkpoints test_results 2>/dev/null || true
}

# wait for any trainer that is already running
while pgrep -f "r[u]n.py --task_name" > /dev/null; do sleep 90; done
say "LOOKBACK_SWEEP_START"

# ---- phase A: PEMS08, all seven models, two horizons
for m in MixFLinearX8 iTransformer Informer Autoformer FEDformer Pyraformer DLinear; do
  for L in 96 336 672; do
    for P in 720 96; do run_one "$m" PEMS08 170 16 "$L" "$P"; done
  done
done
say "PHASE_A_DONE"

# ---- phase B: PEMS04, four models, long horizon
for m in MixFLinearX8 iTransformer Informer DLinear; do
  for L in 96 336 672; do run_one "$m" PEMS04 307 16 "$L" 720; done
done
say "PHASE_B_DONE"

# ---- phase C: Traffic (862 sensors, hourly), four models, long horizon
for m in MixFLinearX8 iTransformer Informer DLinear; do
  for L in 96 336 672; do run_one "$m" traffic 862 8 "$L" 720; done
done
say "LOOKBACK_SWEEP_DONE"
