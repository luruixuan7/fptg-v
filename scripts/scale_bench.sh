set -u
cd /home/project/data/fptg2
PY=/home/vipuser/anaconda3/bin/python
say () { echo "$(date +%m-%d\ %H:%M) $*" >> scale.log; }
mkdir -p scale_logs
bench () {   # model data enc bs tag
  m=$1; d=$2; enc=$3; bs=$4; tag=$5
  say "start $m $tag"
  ./train_locked.sh $PY -u run.py --task_name long_term_forecast --is_training 1 --root_path ./dataset/ \
    --data_path "$d.csv" --model_id "sc_${m}_${tag}" --model "$m" --data custom --features M \
    --enc_in "$enc" --seq_len 336 --label_len 48 --pred_len 48 --hidden_size 256 \
    --d_model 256 --d_ff 1024 --e_layers 2 --n_heads 8 \
    --train_epochs 1 --batch_size "$bs" --patience 5 --learning_rate 0.001 --des sc --itr 1 \
    > "scale_logs/${m}_${tag}.log" 2>&1
  t=$(grep -o "cost time: [0-9.]*" "scale_logs/${m}_${tag}.log" | tail -1 | sed 's/cost time: //')
  say "done $m $tag epoch_seconds=$t"
  rm -rf checkpoints test_results 2>/dev/null || true
}
# the two widest arrays, the same two models, so the comparison is like for like
bench MixFLinearX8 traffic 862 8 Traffic862
bench iTransformer traffic 862 8 Traffic862
bench MixFLinearX8 PEMS07 883 8 PEMS07
bench iTransformer PEMS07 883 8 PEMS07
say "SCALE_DONE"
