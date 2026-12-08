
import sys, torch
sys.path.insert(0, '/home/project/data/fptg2/ext_baselines')

class A:
    seq_len = 96; label_len = 48; pred_len = 48
    d_model = 128; d_ff = 256; e_layers = 1; d_layers = 1; n_heads = 8; dropout = 0.1
    embed = 'timeF'; freq = 'h'; enc_in = 8; c_out = 8; activation = 'gelu'
    output_attention = False; factor = 3; moving_avg = 25; distil = True
    individual = 0; top_k = 5; num_kernels = 4; fc_dropout = 0.1; head_dropout = 0.0
    bucket_size = 4; n_hashes = 4; p_hidden_dims = [128, 128]; p_hidden_layers = 2
    embed_size = 128; hidden_size = 256; channel_independence = 0
    task_name = 'long_term_forecast'
    # FACT-specific
    d_conv = 4; core = 0.5; dilation = [1, 2, 1]; mode = 'freq'; padding_mode = 'zeros'; expand = 2
    # FAiT-specific
    patch_len = 16; stride = 8; patch_multi = 2; pe_type = 'inverted'; use_revin = 1
    attn_lookback = 24; seq_inter = 1; temp_patch_len = 4; temp_stride = 2
    down_sampling_layers = 0; down_sampling_method = 'max'; down_sampling_window = 2
    e_layers2 = 1
    # FreDN-specific
    hidden_layers = 1; ksize = 3; auxi_mode = 'rfft'; auxi_type = 'complex'; auxi_loss = 'MAE'
    rda = 4; rdb = 4; beta = 0.5; cutoff_freq_percentage = 0.2; decomp_method = 'moving_avg'
    seg_len = 24; module_first = 1; leg_degree = 1
    # DTFMixer-specific
    decomp_method2 = 'moving_avg'; seg_len2 = 24

CASES = [
    ('FACT', 'models.FACT', 'FACT', dict(d_model=128, d_ff=256, e_layers=1, enc_in=8, pred_len=48)),
    ('FAiT', 'model.FAiT', 'FAiT', dict(d_model=128, d_ff=256, e_layers=1, enc_in=8, pred_len=48)),
    ('FreDN', 'models.FreDN', 'FreDN', dict(d_model=128, d_ff=256, e_layers=1, enc_in=8, pred_len=48)),
    ('DTFMixer', 'models.DTFMixer', 'DTFMixer', dict(d_model=128, d_ff=256, e_layers=1, enc_in=8, pred_len=48)),
]
for repo, modpath, classname, over in CASES:
    sys.path.insert(0, '/home/project/data/fptg2/ext_baselines/' + repo)
    try:
        import importlib
        mod = importlib.import_module(modpath)
        cls = getattr(mod, classname, None) or getattr(mod, 'Model', None)
        a = A()
        for k, v in over.items():
            setattr(a, k, v)
        m = cls(a)
        x = torch.randn(2, a.seq_len, a.enc_in)
        m.eval()
        with torch.no_grad():
            y = m(x, None, None, None)
        print('OK  %-10s params=%d out=%s' % (repo, sum(p.numel() for p in m.parameters()), tuple(y.shape)))
    except Exception as ex:
        print('FAIL %-10s %s: %s' % (repo, type(ex).__name__, str(ex)[:200]))
    sys.path.pop(0)
