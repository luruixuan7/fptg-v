set -u
cd /home/project/data/fptg2
PY=/home/vipuser/anaconda3/bin/python
M=results_master.csv
say () { echo "$(date +%m-%d\ %H:%M) $*" >> fill3.log; }
mkdir -p fill3_logs
run () {
  d=$1; enc=$2; pl=$3
  grep -q "^Pyraformer,$d,$pl," "$M" 2>/dev/null && return
  say "start Pyraformer $d P=$pl d_model=64 batch=4"
  ./train_locked.sh $PY -u run.py --task_name long_term_forecast --is_training 1 --root_path ./dataset/ \
    --data_path "$d.csv" --model_id "${d}_Pyraformer_336_${pl}_d64" --model Pyraformer --data custom --features M \
    --enc_in "$enc" --seq_len 336 --label_len 48 --pred_len "$pl" --hidden_size 256 \
    --d_model 64 --d_ff 256 --e_layers 2 --n_heads 8 \
    --train_epochs 15 --batch_size 4 --patience 5 --learning_rate 0.001 --des fill3 --itr 1 \
    > "fill3_logs/Pyraformer_${d}_${pl}.log" 2>&1
  line=$(grep -o "mse:[0-9.]*, mae:[0-9.]*" "fill3_logs/Pyraformer_${d}_${pl}.log" | tail -1)
  if [ -n "$line" ]; then
    mse=$(echo "$line" | sed 's/mse:\([0-9.]*\).*/\1/'); mae=$(echo "$line" | sed 's/.*mae:\([0-9.]*\)/\1/')
    echo "Pyraformer,$d,$pl,$mse,$mae" >> "$M"
    say "done Pyraformer $d P=$pl $mse"
  else
    say "FAIL Pyraformer $d P=$pl"
  fi
  rm -rf checkpoints test_results 2>/dev/null || true
}
run PEMS07 883 720
run traffic 862 720
say "FILL3_DONE"
