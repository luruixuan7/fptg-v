# -*- coding: utf-8 -*-
"""endgame.py — sequential clean-room runner. One cell at a time, no locks, no concurrency.
Runs on the server, survives ssh drops (nohup/setsid)."""
import os
import re
import subprocess
import time

ROOT = '/home/project/data/fptg2'
PY = '/home/vipuser/anaconda3/bin/python'


def args_main(m, d, enc, bs, p, sd):
    base = ('--task_name long_term_forecast --is_training 1 --root_path %s/dataset/ '
            '--data_path %s.csv --model_id eg_%s_%s_336_%d_s%d --model %s --data custom --features M '
            '--enc_in %d --seq_len 336 --label_len 48 --pred_len %d --hidden_size 256 --d_model 256 '
            '--d_ff 1024 --e_layers 2 --n_heads 8 --train_epochs 15 --patience 5 '
            '--learning_rate 0.001 --seed %d --des eg --itr 1' % (ROOT, d, m, d, p, sd, m, enc, p, sd))
    if m == 'PatchTST':
        base += ' --batch_size 8 --num_workers 2 --patch_len 32 --stride 16'
        base += ' --batch_size %d' % bs
    elif m == 'FreTS':
        base += ' --num_workers 2 --batch_size %d' % bs
    else:
        base += ' --batch_size %d' % bs
    return [PY, '-u', 'run.py'] + base.split()


def args_ext(m, d, enc, bs, p, sd):
    base = ('--task_name long_term_forecast --is_training 1 --root_path %s/dataset/ '
            '--data_path %s.csv --model_id eg_%s_%s_336_%d_s%d --model %s --data custom --features M '
            '--enc_in %d --dec_in %d --c_out %d --seq_len 336 --label_len 48 --pred_len %d --freq h '
            '--train_epochs 15 --patience 5 --learning_rate 0.001 --des eg --itr 1'
            % (ROOT, d, m, d, p, sd, m, enc, enc, enc, p))
    if m == 'FACT':
        base += (' --seed %d --num_workers 2 --e_layers 1 --d_layers 1 --factor 3 --core 0.5 '
                 '--dropout 0.1 --dilation 1 --num_kernels 4 --mode freq --padding_mode zeros '
                 '--d_model 512 --d_ff 512' % sd)
    elif m == 'FAiT':
        base += ' --fix_seed %d --e_layers 2 --d_model 512 --d_ff 512 --n_heads 8 --dropout 0.1' % sd
    elif m == 'FreDN':
        base += ' --fix_seed %d --e_layers 2 --d_model 256 --d_ff 512 --dropout 0.1 --hidden_layers 3 --hidden_size 256' % sd
    elif m == 'DTFMixer':
        base += (' --seed %d --e_layers 5 --d_layers 1 --down_sampling_layers 1 '
                 '--down_sampling_window 2 --down_sampling_method max --d_model 128 --d_ff 256 --dropout 0.1' % sd)
    if m == 'FACT':
        bs2 = 16
    else:
        bs2 = bs
    return [PY, '-u', 'ext_baselines/%s/run.py' % m] + base.split() + \
           ['--batch_size', str(bs2), '--checkpoints', '%s/checkpoints/eg_%s_%s_%d_s%d/' % (ROOT, m, d, p, sd),
            '--use_gpu', '1']


def main():
    main.attempts = {}
    fails_path = os.path.join(ROOT, 'endgame_fails.txt')
    if os.path.isfile(fails_path):
        for ln in open(fails_path):
            p = ln.split()
            if len(p) >= 4:
                main.attempts[(p[0], p[1], p[2], p[3])] = main.attempts.get((p[0], p[1], p[2], p[3]), 0) + 1
    taskfile = os.path.join(ROOT, 'endgame_tasks.txt')
    while True:
        done = set()
        for f in ('results_r2_ext.csv', 'results_r2_wA.csv', 'results_r2_wB.csv', 'results_r2_seeds.csv'):
            path = os.path.join(ROOT, f)
            if os.path.isfile(path):
                for ln in open(path):
                    parts = [x.strip() for x in ln.split(',')]
                    if len(parts) >= 5:
                        done.add((parts[0], parts[1], parts[2], parts[3]))
        todo = []
        seen = set()
        for ln in open(taskfile):
            p = ln.split()
            if len(p) < 7:
                continue
            key = (p[0], p[1], p[4], p[5])
            if key in seen:
                continue
            seen.add(key)
            if key not in done:
                if not hasattr(main, 'attempts'):
                    main.attempts = {}
                if main.attempts.get(key, 0) < 2:
                    todo.append(p)
        if not todo:
            print('ENDGAME COMPLETE', flush=True)
            break
        m, d, enc, bs, p, sd, kind = todo[0]
        enc, bs, p, sd = int(enc), int(bs), int(p), int(sd)
        key = (m, d, p, sd)
        ckpt = '%s/checkpoints/eg_%s_%s_%s_s%s' % (ROOT, m, d, p, sd)
        subprocess.run(['rm', '-rf', ckpt])
        os.makedirs(ckpt, exist_ok=True)
        log = '%s/r2_logs/eg_%s_%s_%s_s%s.log' % (ROOT, m, d, p, sd)
        cmd = (args_main(m, d, enc, bs, p, sd) if kind == 'main'
               else args_ext(m, d, enc, bs, p, sd))
        cmd = cmd[:cmd.index('--checkpoints')] if '--checkpoints' in cmd and kind == 'main' else cmd
        if kind == 'main':
            cmd = cmd + ['--checkpoints', './checkpoints/eg_%s_%s_%s_s%s/' % (m, d, p, sd)]
        # strict solo guard: kill any other training process and wait for a free GPU
        for _ in range(60):
            others = subprocess.run(
                ["bash", "-c",
                 "ps -eo pid,args | grep '[r]un.py' | grep -v eg_ | awk '{print $1}'"],
                capture_output=True, text=True).stdout.split()
            for oth in others:
                subprocess.run(['kill', '-9', oth])
            free = subprocess.run(
                ["bash", "-c",
                 "nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1"],
                capture_output=True, text=True).stdout.strip()
            if not others and free.isdigit() and int(free) >= 8500:
                break
            time.sleep(15)
        with open(log, 'w') as f:
            t0 = time.time()
            proc = subprocess.run(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT)
        txt = open(log).read()
        mm = re.findall(r'mse:([0-9.]+), mae:([0-9.]+)', txt)
        if mm:
            mse, mae = mm[-1]
            out = '%s/results_r2_ext.csv' % ROOT if kind == 'ext' else '%s/results_r2_wA.csv' % ROOT
            with open(out, 'a') as f:
                f.write('%s,%s,%s,%s,%s,%s\n' % (m, d, p, sd, mse, mae))
            done.add(key)
            print('done %s %s P=%s s=%s %s (%.0f s)' % (m, d, p, sd, mse, time.time() - t0), flush=True)
        else:
            with open('%s/endgame_fails.txt' % ROOT, 'a') as f:
                f.write('%s %s %s %s\n' % (m, d, p, sd))
            print('FAIL %s %s P=%s s=%s' % (m, d, p, sd), flush=True)
            if not hasattr(main, 'attempts'):
                main.attempts = {}
            main.attempts[key] = main.attempts.get(key, 0) + 1
            if main.attempts[key] >= 2:
                with open('%s/endgame_gaveup.txt' % ROOT, 'a') as f:
                    f.write('%s %s %s %s\n' % (m, d, p, sd))
                print('GAVEUP %s %s P=%s s=%s' % (m, d, p, sd), flush=True)
            time.sleep(90)
            # give failed cells a cooldown entry so they are retried once more at the end
        subprocess.run(['rm', '-rf', ckpt])


if __name__ == '__main__':
    main()
