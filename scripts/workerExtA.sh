#!/bin/bash
set -u
W=A; OUT=extA
cd /home/project/data/fptg2
PY=/home/vipuser/anaconda3/bin/python
say () { echo "$(date +%m-%d/%H:%M) ext$W $*" >> r2_queue.log; }
run_args () {
  local m=$1 d=$2 enc=$3 pl=$4 sd=$5
  local base="--task_name long_term_forecast --is_training 1 --root_path /home/project/data/fptg2/dataset/ --data_path $d.csv --model_id ${d}_${m}_336_${pl}_s${sd} --model $m --data custom --features M --enc_in $enc --dec_in $enc --c_out $enc --seq_len 336 --label_len 48 --pred_len $pl --freq h --train_epochs 15 --patience 5 --learning_rate 0.001 --des ext --itr 1"
  case "$m" in
    FACT)      echo "$base --seed $sd --num_workers 2 --e_layers 1 --d_layers 1 --factor 3 --core 0.5 --dropout 0.1 --dilation 1 --num_kernels 4 --mode freq --padding_mode zeros --d_model 512 --d_ff 512" ;;
    FAiT)      echo "$base --fix_seed $sd --e_layers 2 --d_model 512 --d_ff 512 --n_heads 8 --dropout 0.1" ;;
    FreDN)     echo "$base --fix_seed $sd --e_layers 2 --d_model 256 --d_ff 512 --dropout 0.1 --hidden_layers 3 --hidden_size 256" ;;
    DTFMixer)  echo "$base --seed $sd --e_layers 5 --d_layers 1 --down_sampling_layers 1 --down_sampling_window 2 --down_sampling_method max --d_model 128 --d_ff 256 --dropout 0.1" ;;
  esac
}
skip_mem () {
  case "$1:$2" in
    FAiT:PEMS03|FAiT:PEMS04|FAiT:PEMS07|FAiT:PEMS-BAY|FAiT:traffic|FAiT:Traffic|FAiT:Electricity|FAiT:electricity|FreDN:PEMS03|FreDN:PEMS04|FreDN:PEMS07|FreDN:PEMS-BAY|FreDN:traffic|FreDN:Traffic|FreDN:Electricity|FreDN:electricity|FAiT:solar|FreDN:solar|DTFMixer:solar|FAiT:Solar|FreDN:Solar|DTFMixer:Solar)
      echo 1 ;;
    *)
      echo 0 ;;
  esac
}
while true; do
  exec 8>/home/project/data/fptg2/.ext.lock
  flock 8
  n=$(cat .ext.next 2>/dev/null || echo 1)
  line=$(sed -n "${n}p" tasks_ext.txt 2>/dev/null)
  if [ -z "$line" ]; then
    flock -u 8
    say "NO_MORE_TASKS"
    break
  fi
  echo $((n + 1)) > .ext.next
  flock -u 8
  set -- $line
  m=$1; d=$2; enc=$3; bs=$4; pl=$5; sd=$6
  case "$m" in FACT) bs=16 ;; esac
  grep -q "^$m,$d,$pl,$sd," results_r2_ext.csv 2>/dev/null && continue
  if [ "$(skip_mem "$m" "$d")" = "1" ]; then
    echo "$m,$d,$pl,$sd,SKIP_MEM" >> results_r2_skipped.csv
    say "SKIP_MEM $m $d P=$pl"
    continue
  fi
  while true; do
    freegb=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
    freeD=$(df -m /home/project/data | tail -1 | awk '{print $4}')
    freeR=$(free -m | awk 'NR==2 {print $7}')
    needR=4096
    case "$m" in FACT) needR=8000 ;; FAiT|FreDN) needR=6000 ;; esac
    needgb=4200
    case "$m" in DTFMixer) needgb=6500 ;; esac
    [ -n "$freegb" ] && [ "$freegb" -ge "$needgb" ] && [ -n "$freeD" ] && [ "$freeD" -ge 2048 ] && [ -n "$freeR" ] && [ "$freeR" -ge "$needR" ] && break
    sleep 90
  done
  ckpt="checkpoints/${m}_${d}_${pl}_s${sd}"
  mkdir -p "$ckpt"
  say "start $m $d P=$pl seed=$sd"
  args=$(run_args "$m" "$d" "$enc" "$pl" "$sd")
  if [ "$m" = "DTFMixer" ]; then
    exec 7>/home/project/data/fptg2/.heavy.lock
    flock 7
  fi
  echo yes | ./train_locked_w$W.sh $PY -u ext_baselines/$m/run.py $args --batch_size "$bs" \
    --checkpoints "/home/project/data/fptg2/$ckpt/" --use_gpu 1 \
    > "r2_logs/${m}_${d}_${pl}_s${sd}.log" 2>&1
  line=$(grep -o "mse:[0-9.]*, mae:[0-9.]*" "r2_logs/${m}_${d}_${pl}_s${sd}.log" | tail -1)
  if [ -n "$line" ]; then
    mse=$(echo "$line" | sed 's/mse:\([0-9.]*\).*/\1/'); mae=$(echo "$line" | sed 's/.*mae:\([0-9.]*\)/\1/')
    echo "$m,$d,$pl,$sd,$mse,$mae" >> results_r2_ext.csv
    say "done $m $d P=$pl seed=$sd $mse"
  else
    say "FAIL $m $d P=$pl seed=$sd"
  fi
  pkill -9 -f "${m}_${d}_336_${pl}_s${sd}" 2>/dev/null || true
  pkill -9 -f "${m}_${d}_${pl}_${sd}" 2>/dev/null || true
  if [ "$m" = "DTFMixer" ]; then
    flock -u 7
  fi
  rm -rf "$ckpt" 2>/dev/null || true
done
