set -u
cd /home/project/data/fptg2
PY=/home/vipuser/anaconda3/bin/python
OUT=results_ablation.csv
LOG=abl_logs
mkdir -p "$LOG"
[ -f "$OUT" ] || echo "model,dataset,pred_len,mse,mae" > "$OUT"
say () { echo "$(date +%m-%d\ %H:%M) $*" >> abl.log; }
run_one () {
  m=$1; d=$2; enc=$3; bs=$4; pl=$5
  grep -q "^$m,$d,$pl," "$OUT" 2>/dev/null && return
  avail=$(free -g | awk 'NR==2 {print $7}')
  while [ "$avail" -lt 8 ]; do sleep 120; avail=$(free -g | awk 'NR==2 {print $7}'); done
  say "start $m $d P=$pl"
  ./train_locked.sh $PY -u run.py --task_name long_term_forecast --is_training 1 --root_path ./dataset/ \
    --data_path "$d.csv" --model_id "${d}_${m}_336_${pl}" --model "$m" --data custom --features M \
    --enc_in "$enc" --seq_len 336 --label_len 48 --pred_len "$pl" --hidden_size 256 \
    --d_model 256 --d_ff 1024 --e_layers 2 --n_heads 8 \
    --train_epochs 15 --batch_size "$bs" --patience 5 --learning_rate 0.001 --des abl --itr 1 \
    > "$LOG/${m}_${d}_${pl}.log" 2>&1
  line=$(grep -o "mse:[0-9.]*, mae:[0-9.]*" "$LOG/${m}_${d}_${pl}.log" | tail -1)
  if [ -n "$line" ]; then
    mse=$(echo "$line" | sed 's/mse:\([0-9.]*\).*/\1/'); mae=$(echo "$line" | sed 's/.*mae:\([0-9.]*\)/\1/')
    echo "$m,$d,$pl,$mse,$mae" >> "$OUT"; say "done $m $d P=$pl $mse"
  else
    say "FAIL $m $d P=$pl"
  fi
  rm -rf checkpoints test_results 2>/dev/null || true
}
for m in MixFLinearAblFreq MixFLinearAblPhase MixFLinearAblFiLM MixFLinearAblHead MixFLinearAblTemp MixFLinearAblXV; do
  for pl in 48 336; do
    run_one "$m" traffic 862 8 "$pl"
    run_one "$m" PEMS07 883 8 "$pl"
    run_one "$m" PEMS08 170 16 "$pl"
  done
done
say "ABLATION_DONE"
