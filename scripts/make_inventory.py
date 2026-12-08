import io
import collections

TRAFFIC = ['PEMS-BAY', 'PEMS03', 'PEMS04', 'PEMS07', 'PEMS08', 'Traffic']
HOR = ['48', '96', '192', '336', '720']
MODELS = ['MixFLinearX8', 'DLinear', 'RLinear', 'GLinear', 'FITS', 'MixLinear', 'PaiFilter',
          'iTransformer', 'Informer', 'Autoformer', 'FEDformer', 'Pyraformer']
NAME = {'traffic': 'Traffic'}
cells = collections.defaultdict(set)


def load(path, model=None):
    try:
        text = io.open(path, encoding='utf-8-sig').read()
    except IOError:
        return 0
    n = 0
    for line in text.splitlines():
        p = line.split(',')
        if len(p) == 5 and p[2].isdigit():
            m = model or p[0]
            cells[m].add((NAME.get(p[1], p[1]), p[2]))
            n += 1
    return n


print('loaded:', load('results_master.csv'), 'master rows')
print('loaded:', load('results_it_256.csv', 'iTransformer'), 'iTransformer rows')
print('loaded:', load('it_pems0408.csv', 'iTransformer'), 'pems0408 rows')
print('loaded:', load('results_it_pems07.csv', 'iTransformer'), 'pems07 rows')

lines = ['# 数据覆盖清单（服务器 fptg2）', '', '| 模型 | ' + ' | '.join(TRAFFIC) + ' |',
         '|---' * (len(TRAFFIC) + 1) + '|']
missing = []
for m in MODELS:
    row = []
    for ds in TRAFFIC:
        n = sum(1 for h in HOR if (ds, h) in cells[m])
        row.append('%d/5' % n)
        for h in HOR:
            if (ds, h) not in cells[m]:
                missing.append('%s,%s,%s' % (m, ds, h))
    lines.append('| %s | %s |' % (m, ' | '.join(row)))
lines.append('')
lines.append('## 缺失格（共 %d）' % len(missing))
lines += ['- ' + x for x in missing]
io.open('DATA_INVENTORY.md', 'w', encoding='utf-8').write('\n'.join(lines) + '\n')
print('\n'.join(lines[:16]))
print('...missing:', len(missing))
