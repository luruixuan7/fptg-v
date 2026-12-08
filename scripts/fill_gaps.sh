set -u
cd /home/project/data/fptg2
PY=/home/vipuser/anaconda3/bin/python
M=results_master.csv
say () { echo "$(date +%m-%d\ %H:%M) $*" >> fill.log; }
mkdir -p fill_logs
run_one () {
  m=$1; d=$2; enc=$3; bs=$4; pl=$5
  grep -q "^$m,$d,$pl," "$M" 2>/dev/null && return
  ./train_locked.sh $PY -u run.py --task_name long_term_forecast --is_training 1 --root_path ./dataset/ \
    --data_path "$d.csv" --model_id "${d}_${m}_336_${pl}" --model "$m" --data custom --features M \
    --enc_in "$enc" --seq_len 336 --label_len 48 --pred_len "$pl" --hidden_size 256 \
    --d_model 256 --d_ff 1024 --e_layers 2 --n_heads 8 \
    --train_epochs 15 --batch_size "$bs" --patience 5 --learning_rate 0.001 --des fill --itr 1 \
    > "fill_logs/${m}_${d}_${pl}.log" 2>&1
  line=$(grep -o "mse:[0-9.]*, mae:[0-9.]*" "fill_logs/${m}_${d}_${pl}.log" | tail -1)
  if [ -n "$line" ]; then
    mse=$(echo "$line" | sed 's/mse:\([0-9.]*\).*/\1/'); mae=$(echo "$line" | sed 's/.*mae:\([0-9.]*\)/\1/')
    echo "$m,$d,$pl,$mse,$mae" >> "$M"; say "done $m $d P=$pl $mse"
  else
    say "FAIL $m $d P=$pl"
  fi
  rm -rf checkpoints test_results 2>/dev/null || true
}
# the only gaps left in the twelve-model grid
for pl in 336 720; do run_one MixFLinearX8 solar 137 16 "$pl"; done
# and the traffic side of X8 is already complete; verify nothing else is missing at the end
say "FILL_DONE"
