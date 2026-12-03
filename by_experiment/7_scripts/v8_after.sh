set -u
cd /home/project/data/fptg2
# wait for the baseline queue to finish so only one trainer runs at a time
while pgrep -f "f[i]nal_queue.sh" > /dev/null; do sleep 180; done
while pgrep -f "r[u]n.py --task_name" > /dev/null; do sleep 120; done
echo "$(date +%m-%d\ %H:%M) final queue idle, starting v8 screening" >> v8_after.log
setsid nohup bash screen.sh MixFLinearX8 > screen8_out.log 2>&1 < /dev/null &
sleep 20
pgrep -af "s[c]reen.sh" | head -1
