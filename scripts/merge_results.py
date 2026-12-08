
import io, os
REMOTE = '/home/project/data/fptg2'
rows = {}
order = []
for fname in ('results_r2_seeds.csv', 'results_r2_wA.csv', 'results_r2_wB.csv', 'results_r2_ext.csv'):
    p = REMOTE + '/' + fname
    if not os.path.isfile(p):
        continue
    for line in io.open(p, encoding='utf-8', errors='replace').read().splitlines():
        parts = [x.strip() for x in line.split(',')]
        if len(parts) < 6 or parts[0] in ('', 'model'):
            continue
        key = (parts[0], parts[1], parts[2], parts[3])
        if key not in rows:
            rows[key] = line
            order.append(line)
with io.open(REMOTE + '/results_r2_seeds.csv', 'w', encoding='utf-8') as f:
    f.write('model,dataset,pred_len,seed,mse,mae\n')
    f.write('\n'.join(order) + '\n')
print('consolidated %d unique rows into results_r2_seeds.csv' % len(order))
