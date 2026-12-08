# -*- coding: utf-8 -*-
"""Server-side queue reconciliation: any claimed-but-unfinished cell (no CSV row, no done/FAIL
line in the queue log) is re-appended to the end of tasks.txt. Self-heals after crashes/reboots."""
import io
import os
import re

REMOTE = '/home/project/data/fptg2'

next_n = int((io.open(REMOTE + '/.tasks.next', encoding='utf-8').read().strip() or 1))
lines = io.open(REMOTE + '/tasks.txt', encoding='utf-8').read().splitlines()

done_rows = set()
for fname in ('results_r2_seeds.csv', 'results_r2_wA.csv', 'results_r2_wB.csv', 'results_r2_ext.csv'):
    p = REMOTE + '/' + fname
    if not os.path.isfile(p):
        continue
    for line in io.open(p, encoding='utf-8', errors='replace').read().splitlines()[1:]:
        parts = [x.strip() for x in line.split(',')]
        if len(parts) >= 6 and parts[0] and parts[0] != 'model':
            done_rows.add((parts[0], parts[1], parts[2], parts[3]))

finished = set()
log = io.open(REMOTE + '/r2_queue.log', encoding='utf-8', errors='replace').read()
for mm in re.finditer(r'(?:done|FAIL)\s+(\S+)\s+(\S+)\s+P=(\d+)\s+seed=(\d+)', log):
    finished.add((mm.group(1), mm.group(2), mm.group(3), mm.group(4)))

reappend = []
for i, line in enumerate(lines, 1):
    if i >= next_n:
        break
    parts = line.split()
    if len(parts) != 6:
        continue
    key = (parts[0], parts[1], parts[4], parts[5])
    if key not in done_rows and key not in finished:
        reappend.append(line)

if reappend:
    with io.open(REMOTE + '/tasks.txt', 'a', encoding='utf-8') as f:
        f.write('\n'.join(reappend) + '\n')
print('reappended %d claimed-but-unfinished cells' % len(reappend))
