#!/bin/bash
# Refuses to start a queue when another queue or trainer is already alive.
cd /home/project/data/fptg2
nq=$(ps -eo args | grep -E "[a-z0-9_]+_?(queue|screen)\.sh" | grep -v grep | grep -vc launch)
nt=$(ps -eo args | grep -c "r[u]n.py --task_name")
echo "preflight: queues=$nq trainers=$nt"
if [ "$nq" -gt 0 ] || [ "$nt" -gt 0 ]; then
  echo "PRECHECK_FAIL: another experiment is already running"
  exit 1
fi
echo "PRECHECK_OK"
