#!/bin/bash
# Keeps two models out of the sweep: PatchTST (too slow, dropped on request) and MixFLinear
# (the original FPTG, which is not part of the comparison set). Nothing else is touched.
while true; do
  for pid in $(ps -eo pid,args | grep "r[u]n.py --task_name" | grep -E "PatchTST|--model MixFLinear " | awk '{print $1}'); do
    kill -9 "$pid" 2>/dev/null && echo "$(date +%m-%d\ %H:%M) killed $pid" >> dropped.log
  done
  sleep 45
done
