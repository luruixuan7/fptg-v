#!/bin/bash
# Independent lock so the two workers may train at once.
exec 9>/home/project/data/fptg2/.trainB.lock
if ! flock -w 7200 9; then
  echo "LOCK_TIMEOUT $(date +%H:%M)" >> /home/project/data/fptg2/lock_fail.log
  exit 97
fi
exec "$@"
