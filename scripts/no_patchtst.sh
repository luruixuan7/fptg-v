#!/bin/bash
# The user asked to drop PatchTST. The sweep script still lists it, so this watcher removes any PatchTST trainer
# that appears; every other model is untouched. It writes nothing to the result files.
while true; do
  for pid in $(ps -eo pid,args | grep "r[u]n.py --task_name" | grep "PatchTST" | awk '{print $1}'); do
    kill -9 "$pid" 2>/dev/null && echo "$(date +%m-%d\ %H:%M) killed PatchTST trainer $pid" >> no_patchtst.log
  done
  sleep 45
done
