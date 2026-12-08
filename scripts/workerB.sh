#!/bin/bash
set -u
W=B; OUT=wB
cd /home/project/data/fptg2
PY=/home/vipuser/anaconda3/bin/python
say () { echo "$(date +%m-%d/%H:%M) w$W $*" >> r2_queue.log; }
need_ram () {
  case "$1" in
    PatchTST|FreTS) echo 5000 ;;
    *)        echo 4096 ;;
  esac
}
extra_args () {
  case "$1" in
    PatchTST) echo "--batch_size 8 --num_workers 2 --patch_len 32 --stride 16" ;;
    FreTS)    echo "--num_workers 2" ;;
    *)        echo "" ;;
  esac
}
is_heavy () {
  case "$1" in
    PatchTST|FreTS) echo 1 ;;
    *)        echo 0 ;;
  esac
}
skip_mem () {
  case "$1" in
    PatchTST|FreTS)
      case "$2" in PEMS03|PEMS04|PEMS07|PEMS-BAY|traffic|Traffic|Electricity|electricity) echo 1 ;; *) echo 0 ;; esac ;;
    *)
      echo 0 ;;
  esac
}
while true; do
  exec 8>/home/project/data/fptg2/.tasks.lock
  flock 8
  n=$(cat .tasks.next 2>/dev/null || echo 1)
  line=$(sed -n "${n}p" tasks.txt 2>/dev/null)
  if [ -z "$line" ]; then
    flock -u 8
    say "NO_MORE_TASKS"
    break
  fi
  echo $((n + 1)) > .tasks.next
  flock -u 8
  set -- $line
  m=$1; d=$2; enc=$3; bs=$4; pl=$5; sd=$6
  grep -q "^$m,$d,$pl,$sd," results_r2_seeds.csv 2>/dev/null && continue
  grep -q "^$m,$d,$pl,$sd," results_r2_$OUT.csv 2>/dev/null && continue
  if [ "$(skip_mem "$m" "$d")" = "1" ]; then
    echo "$m,$d,$pl,$sd,SKIP_MEM" >> results_r2_skipped.csv
    say "SKIP_MEM $m $d P=$pl"
    continue
  fi
  nr=$(need_ram "$m")
  while true; do
    freegb=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
    freeD=$(df -m /home/project/data | tail -1 | awk '{print $4}')
    freeR=$(free -m | awk 'NR==2 {print $7}')
    [ -n "$freegb" ] && [ "$freegb" -ge 4200 ] && [ -n "$freeD" ] && [ "$freeD" -ge 2048 ] && [ -n "$freeR" ] && [ "$freeR" -ge "$nr" ] && break
    sleep 90
  done
  ckpt="checkpoints/${m}_${d}_${pl}_s${sd}"
  mkdir -p "$ckpt"
  say "start $m $d P=$pl seed=$sd"
  if [ "$(is_heavy "$m")" = "1" ]; then
    exec 7>/home/project/data/fptg2/.heavy.lock
    flock 7
  fi
  ./train_locked_w$W.sh $PY -u run.py --task_name long_term_forecast --is_training 1 --root_path ./dataset/ \
    --data_path "$d.csv" --model_id "${d}_${m}_336_${pl}_s${sd}" --model "$m" --data custom --features M \
    --enc_in "$enc" --seq_len 336 --label_len 48 --pred_len "$pl" --hidden_size 256 \
    --d_model 256 --d_ff 1024 --e_layers 2 --n_heads 8 --train_epochs 15 $(extra_args "$m") \
    --batch_size "$bs" --patience 5 --learning_rate 0.001 --seed "$sd" --checkpoints "./$ckpt/" --des r2 --itr 1 \
    > "r2_logs/${m}_${d}_${pl}_s${sd}.log" 2>&1
  if [ "$(is_heavy "$m")" = "1" ]; then
    flock -u 7
  fi
  line=$(grep -o "mse:[0-9.]*, mae:[0-9.]*" "r2_logs/${m}_${d}_${pl}_s${sd}.log" | tail -1)
  if [ -n "$line" ]; then
    mse=$(echo "$line" | sed 's/mse:\([0-9.]*\).*/\1/'); mae=$(echo "$line" | sed 's/.*mae:\([0-9.]*\)/\1/')
    echo "$m,$d,$pl,$sd,$mse,$mae" >> results_r2_$OUT.csv
    say "done $m $d P=$pl seed=$sd $mse"
  else
    say "FAIL $m $d P=$pl seed=$sd"
  fi
  pkill -9 -f "${m}_${d}_336_${pl}_s${sd}" 2>/dev/null || true
  pkill -9 -f "${m}_${d}_${pl}_${sd}" 2>/dev/null || true
  rm -rf "$ckpt" 2>/dev/null || true
done
