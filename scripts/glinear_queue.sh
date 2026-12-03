set -u
cd /home/project/data/fptg2
PY=/home/vipuser/anaconda3/bin/python
M=results_master.csv
say () { echo "$(date +%m-%d\ %H:%M) $*" >> glinear.log; }
mkdir -p gl_logs
run_one () {
  m=$1; d=$2; enc=$3; bs=$4; pl=$5
  grep -q "^$m,$d,$pl," "$M" 2>/dev/null && return
  avail=$(free -g | awk 'NR==2 {print $7}')
  while [ "$avail" -lt 8 ]; do sleep 120; avail=$(free -g | awk 'NR==2 {print $7}'); done
  say "start $m $d P=$pl"
  ./train_locked.sh $PY -u run.py --task_name long_term_forecast --is_training 1 --root_path ./dataset/ \
    --data_path "$d.csv" --model_id "${d}_${m}_336_${pl}" --model "$m" --data custom --features M \
    --enc_in "$enc" --seq_len 336 --label_len 48 --pred_len "$pl" --hidden_size 256 \
    --d_model 256 --d_ff 1024 --e_layers 2 --n_heads 8 \
    --train_epochs 15 --batch_size "$bs" --patience 5 --learning_rate 0.001 --des gl --itr 1 \
    > "gl_logs/${m}_${d}_${pl}.log" 2>&1
  line=$(grep -o "mse:[0-9.]*, mae:[0-9.]*" "gl_logs/${m}_${d}_${pl}.log" | tail -1)
  if [ -n "$line" ]; then
    mse=$(echo "$line" | sed 's/mse:\([0-9.]*\).*/\1/'); mae=$(echo "$line" | sed 's/.*mae:\([0-9.]*\)/\1/')
    echo "$m,$d,$pl,$mse,$mae" >> "$M"; say "done $m $d P=$pl $mse"
  else
    say "FAIL $m $d P=$pl"
  fi
  rm -rf checkpoints test_results 2>/dev/null || true
}
# run after the two existing queues so only one trainer is ever active
while pgrep -f "a[l]l_baselines.sh" > /dev/null || pgrep -f "c[l]assic_queue.sh" > /dev/null; do sleep 180; done
while pgrep -f "r[u]n.py --task_name" > /dev/null; do sleep 90; done
say "starting GLinear"
for spec in PEMS-BAY:325:16 PEMS03:358:16 PEMS04:307:16 PEMS08:170:16 PEMS07:883:8 Traffic:862:8; do
  d=$(echo $spec | cut -d: -f1); enc=$(echo $spec | cut -d: -f2); bs=$(echo $spec | cut -d: -f3)
  dfn=$d; [ "$d" = "Traffic" ] && dfn=traffic
  for pl in 48 96 192 336 720; do run_one GLinear "$dfn" "$enc" "$bs" "$pl"; done
done
say "GLINEAR_DONE"
