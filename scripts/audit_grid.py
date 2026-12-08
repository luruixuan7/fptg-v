import io, os, re
HOR = [48, 96, 192, 336, 720]
NONTF = ['DLinear', 'RLinear', 'GLinear', 'FITS', 'MixLinear', 'PaiFilter']
TF = ['iTransformer', 'Informer', 'Autoformer', 'FEDformer', 'Pyraformer']
ALL = ['MixFLinearX8'] + NONTF + TF
TRAFFIC = [('PEMS-BAY', 'PEMS-BAY', 325, 16), ('PEMS04', 'PEMS04', 307, 16),
           ('PEMS07', 'PEMS07', 883, 8), ('PEMS08', 'PEMS08', 170, 16),
           ('Traffic', 'traffic', 862, 8)]
GENERAL = [('ETTh1', 'ETTh1', 7, 32), ('ETTh2', 'ETTh2', 7, 32), ('ETTm1', 'ETTm1', 7, 32),
           ('ETTm2', 'ETTm2', 7, 32), ('Exchange', 'exchange_rate', 8, 32),
           ('Weather', 'weather', 21, 32), ('Solar', 'solar', 137, 16)]
NAME = {'traffic': 'Traffic', 'exchange_rate': 'Exchange', 'weather': 'Weather', 'solar': 'Solar'}
TXT = {'DLinear': 'result_DLinear.txt', 'RLinear': 'result_RLinear.txt', 'GLinear': 'result_GLinear.txt',
       'FITS': 'result_FITS.txt', 'MixLinear': 'result_MixLinear.txt', 'PaiFilter': 'result_PaiFilter.txt'}
EFF = {'FEDformer': 'results_eff_FEDformer.csv', 'Pyraformer': 'results_eff_Pyraformer.csv',
       'Autoformer': 'results_eff_Autoformer.csv', 'Informer': 'results_eff_Informer.csv'}
have = set()
for l in io.open('results_master.csv', encoding='utf-8-sig'):
    p = l.strip().split(',')
    if len(p) == 5 and p[2].isdigit():
        try:
            have.add((p[0], NAME.get(p[1], p[1]), int(p[2])))
        except ValueError:
            pass
for fn in ('results_it_256.csv', 'results_it_pems07.csv'):
    if not os.path.exists(fn):
        continue
    for l in io.open(fn, encoding='utf-8-sig'):
        p = l.strip().split(',')
        if len(p) == 5 and p[2].isdigit():
            have.add(('iTransformer', p[1], int(p[2])))
ARCH = '/home/project/mixf1/tsf_baselines'
for m, fn in EFF.items():
    p = os.path.join(ARCH, fn)
    if not os.path.exists(p):
        continue
    for l in io.open(p, encoding='utf-8-sig'):
        q = l.strip().split(',')
        if len(q) == 5 and q[2].isdigit():
            have.add((m, NAME.get(q[1], q[1]), int(q[2])))
for m, fn in TXT.items():
    p = os.path.join('/home/project/mixf1', fn)
    if not os.path.exists(p):
        continue
    cur = None
    for l in io.open(p, encoding='utf-8', errors='replace'):
        mm = re.match(r'RESULTS:\s*\w+\s*-\s*(\S+)', l.strip())
        if mm:
            cur = mm.group(1); continue
        q = l.split()
        if cur and len(q) >= 3 and q[0] in ('48', '96', '192', '336', '720'):
            have.add((m, cur, int(q[0])))

missing = []
for title, group in (('TRAFFIC', TRAFFIC), ('GENERAL', GENERAL)):
    print('==', title)
    for name, fname, enc, bs in group:
        miss = [(m, h) for m in ALL for h in HOR if (m, name, h) not in have]
        print('   %-10s missing %d' % (name, len(miss)))
        for m, h in miss:
            print('      %-14s P=%d' % (m, h))
            missing.append((m, fname, enc, bs, h))
io.open('gap_list.txt', 'w', encoding='utf-8').write('\n'.join('%s,%s,%d,%d,%d' % x for x in missing))
print('\nTOTAL GAPS:', len(missing))
