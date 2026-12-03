set -u
cd /home/project/data/fptg2
# second pass: every cell already in the result files is skipped, the failed ones are retried
while pgrep -f "f[i]nal_queue.sh" > /dev/null; do sleep 180; done
while pgrep -f "r[u]n.py --task_name" > /dev/null; do sleep 120; done
echo "$(date +%m-%d\ %H:%M) second pass start" >> retry.log
setsid nohup bash final_queue.sh >> final_out2.log 2>&1 < /dev/null &
sleep 10
echo "second pass launched: $(pgrep -cf 'f[i]nal_queue.sh') queue(s)"
