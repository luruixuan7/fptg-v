set -u
cd /home/project/data/fptg2
PY=/home/vipuser/anaconda3/bin/python
OUT=results_screen_MixFLinearX8.csv
LOG=screen_logs
say () { echo "$(date +%m-%d\ %H:%M) $*" >> screen.log; }
for pl in 48 96 192 336 720; do
  grep -q "^MixFLinearX8,Traffic,$pl," "$OUT" 2>/dev/null && continue
  avail=$(free -g | awk 'NR==2 {print $7}')
  while [ "$avail" -lt 8 ]; do sleep 120; avail=$(free -g | awk 'NR==2 {print $7}'); done
  say "start MixFLinearX8 Traffic P=$pl (lowercase file)"
  ./train_locked.sh $PY -u run.py --task_name long_term_forecast --is_training 1 --root_path ./dataset/ \
    --data_path traffic.csv --model_id "Traffic_MixFLinearX8_336_${pl}" --model MixFLinearX8 --data custom \
    --features M --enc_in 862 --seq_len 336 --label_len 48 --pred_len "$pl" --hidden_size 256 \
    --d_model 256 --d_ff 1024 --e_layers 2 --n_heads 8 \
    --train_epochs 15 --batch_size 8 --patience 5 --learning_rate 0.001 --des scr --itr 1 \
    > "$LOG/MixFLinearX8_Traffic_${pl}.log" 2>&1
  line=$(grep -o "mse:[0-9.]*, mae:[0-9.]*" "$LOG/MixFLinearX8_Traffic_${pl}.log" | tail -1)
  if [ -n "$line" ]; then
    mse=$(echo "$line" | sed 's/mse:\([0-9.]*\).*/\1/'); mae=$(echo "$line" | sed 's/.*mae:\([0-9.]*\)/\1/')
    echo "MixFLinearX8,Traffic,$pl,$mse,$mae" >> "$OUT"
    say "done MixFLinearX8 Traffic P=$pl $mse"
  else
    say "FAIL MixFLinearX8 Traffic P=$pl"
  fi
  rm -rf checkpoints test_results 2>/dev/null || true
done
say "TRAFFIC_FIX_DONE"
