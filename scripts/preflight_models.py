
import sys, torch
sys.path.insert(0, '/home/project/data/fptg2')
import os
os.chdir('/home/project/data/fptg2')

class A:
    seq_len = 336; label_len = 48; pred_len = 48
    d_model = 256; d_ff = 1024; e_layers = 2; n_heads = 8; dropout = 0.1
    embed = 'timeF'; freq = 'h'; enc_in = 307; c_out = 307; activation = 'gelu'
    output_attention = False; factor = 1; moving_avg = 25; distil = True
    individual = 0; top_k = 5; num_kernels = 6; fc_dropout = 0.1; head_dropout = 0.0
    bucket_size = 4; n_hashes = 4; p_hidden_dims = [128, 128]; p_hidden_layers = 2
    embed_size = 128; hidden_size = 256; channel_independence = 1
    task_name = 'long_term_forecast'; xv_dim = 128; xv_heads = 8

CASES = [
    ('MixFLinearPhaseNoRot', 307, 48),
    ('MixFLinearPhaseNoAmp', 307, 48),
    ('MixFLinearPhaseLinear', 307, 48),
    ('TexFilter', 862, 48),
    ('PatchTST', 862, 48),
    ('FreTS', 862, 48),
    ('MixFLinearAblBin', 170, 48),
    ('MixFLinearAblXV', 325, 336),
    ('MixFLinearX8', 883, 720),
]
for name, enc, pl in CASES:
    a = A(); a.enc_in = enc; a.pred_len = pl
    try:
        mod = __import__('models.%s' % name, fromlist=['Model'])
        m = mod.Model(a)
        x = torch.randn(2, 336, enc)
        y = m(x, None, None, None)
        loss = y.float().mean()
        loss.backward()
        print('OK %-24s C=%-4d T=%-4d params=%d out=%s' % (name, enc, pl, sum(p.numel() for p in m.parameters()), tuple(y.shape)))
    except Exception as ex:
        print('FAIL %-24s C=%-4d T=%-4d %s' % (name, enc, pl, type(ex).__name__ + ': ' + str(ex)[:150]))
