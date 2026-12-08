set -u
cd /home/project/data/fptg2
while pgrep -f "f[o]cus_it.sh" > /dev/null; do sleep 180; done
while pgrep -f "s[c]reen.sh" > /dev/null; do sleep 180; done
while pgrep -f "r[u]n.py --task_name" > /dev/null; do sleep 120; done
echo "$(date +%m-%d\ %H:%M) focused work finished, resuming baselines" >> resume.log
setsid nohup bash final_queue.sh > final_out3.log 2>&1 < /dev/null &
sleep 10
echo "baselines resumed: $(pgrep -cf 'f[i]nal_queue.sh') queue(s)" >> resume.log
