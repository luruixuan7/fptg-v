#!/bin/bash
# Runs a command while holding the global training lock. Only one trainer can ever be active.
exec 9>/home/project/data/fptg2/.train.lock
if ! flock -w 7200 9; then
  echo "LOCK_TIMEOUT $(date +%H:%M)" >> /home/project/data/fptg2/lock_fail.log
  exit 97
fi
exec "$@"
