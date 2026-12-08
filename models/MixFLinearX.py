import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from layers.RevIN import RevIN


class CrossVariate(nn.Module):
    """Low-rank attention across variables.

    Every channel is embedded from its own lookback into a d-dimensional token, the tokens attend to each other, and
    the attended representation is projected to the horizon. The number of parameters does not depend on the channel
    count (the projections are shared), and the attention matrix is (B, C, C), so a 883-channel benchmark costs about
    25 MB at batch 8. A scalar alpha, initialised at zero, scales the whole branch, so training starts from exactly
    the channel-independent model and the branch is only used if it helps.
    """

    def __init__(self, seq_len, pred_len, d=32, heads=4, dropout=0.1):
        super().__init__()
        self.d = d
        self.heads = heads
        self.embed = nn.Linear(seq_len, d)
        self.q = nn.Linear(d, d)
        self.k = nn.Linear(d, d)
        self.v = nn.Linear(d, d)
        self.norm = nn.LayerNorm(d)
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(d, pred_len)
        self.alpha = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        # x: (B, C, L) already instance-normalised
        z = self.embed(x)                                  # (B, C, d)
        B, C, d = z.shape
        h = self.heads
        q = self.q(z).view(B, C, h, d // h).transpose(1, 2)   # (B, h, C, d/h)
        k = self.k(z).view(B, C, h, d // h).transpose(1, 2)
        v = self.v(z).view(B, C, h, d // h).transpose(1, 2)
        attn = torch.softmax(q @ k.transpose(-2, -1) / math.sqrt(d // h), dim=-1)
        attn = self.drop(attn)
        z2 = (attn @ v).transpose(1, 2).reshape(B, C, d)
        z2 = self.norm(z + z2)
        p = self.out(z2)                                   # (B, C, pred_len)
        return self.alpha * p


class Model(nn.Module):
    """MixFLinear-X: the channel-independent frequency/phase model plus a low-rank cross-variate branch.

    The original branches are unchanged; the new branch is added at the output, gated by a scalar that starts at zero.
    """

    def __init__(self, configs):
        super(Model, self).__init__()
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.C = configs.enc_in
        self.hidden = min(max(self.seq_len * 2, self.pred_len * 2), 1024)
        self.freq_bins = self.seq_len // 2 + 1
        self.freq_hidden = self.freq_bins * 2
        self.dr = 0.1
        self.scale = 0.02
        self.revin = RevIN(self.C)

        self.f1_r = nn.Linear(self.freq_bins, self.freq_hidden); self.f1_i = nn.Linear(self.freq_bins, self.freq_hidden)
        self.f1_ln = nn.LayerNorm(self.freq_hidden)
        self.f2_r = nn.Linear(self.freq_hidden, self.freq_hidden); self.f2_i = nn.Linear(self.freq_hidden, self.freq_hidden)
        self.f2_ln = nn.LayerNorm(self.freq_hidden)
        self.f3_r = nn.Linear(self.freq_hidden, self.freq_bins); self.f3_i = nn.Linear(self.freq_hidden, self.freq_bins)
        self.f3_ln = nn.LayerNorm(self.freq_bins)
        self.f_gate_r = nn.Parameter(self.scale * torch.randn(self.freq_bins))
        self.f_gate_i = nn.Parameter(self.scale * torch.randn(self.freq_bins))
        self.f_post_ln = nn.LayerNorm(self.seq_len); self.f_post_dr = nn.Dropout(self.dr)
        self.film1_g = nn.Linear(self.seq_len, self.hidden); self.film1_b = nn.Linear(self.seq_len, self.hidden)
        self.film2_g = nn.Linear(self.seq_len, self.seq_len); self.film2_b = nn.Linear(self.seq_len, self.seq_len)
        self.f_pred = nn.Sequential(nn.Linear(self.seq_len, self.hidden), nn.GELU(), nn.Dropout(self.dr),
                                    nn.Linear(self.hidden, self.pred_len))
        self.t_fc1 = nn.Linear(self.seq_len, self.hidden); self.t_ln1 = nn.LayerNorm(self.hidden)
        self.t_a1 = nn.GELU(); self.t_d1 = nn.Dropout(self.dr)
        self.t_fc2 = nn.Linear(self.hidden, self.seq_len); self.t_ln2 = nn.LayerNorm(self.seq_len)
        self.t_a2 = nn.GELU(); self.t_d2 = nn.Dropout(self.dr)
        self.t_head = nn.Linear(self.seq_len, self.pred_len)
        self.s1 = nn.Sequential(nn.Linear(self.seq_len, self.hidden), nn.GELU(), nn.Dropout(self.dr),
                                nn.Linear(self.hidden, self.pred_len))
        self.s2 = nn.Sequential(nn.Linear(self.seq_len, self.seq_len // 2), nn.GELU(),
                                nn.Linear(self.seq_len // 2, self.pred_len))
        k = torch.arange(self.freq_bins, dtype=torch.float32)
        self.register_buffer('phase_adv', 2 * math.pi * k * self.pred_len / self.seq_len)
        self.phase_amp = nn.Parameter(torch.zeros(self.freq_bins))
        self.phase_linear = nn.Linear(self.seq_len, self.pred_len)
        nn.init.zeros_(self.phase_linear.weight); nn.init.zeros_(self.phase_linear.bias)
        self.phase_weight = nn.Parameter(torch.zeros(self.C))
        self.g_time = nn.Parameter(torch.zeros(self.C, 3))
        self.g_freq = nn.Parameter(torch.zeros(self.C))

        d = int(getattr(configs, 'xv_dim', 32) or 32)
        h = int(getattr(configs, 'xv_heads', 4) or 4)
        self.xv = CrossVariate(self.seq_len, self.pred_len, d=d, heads=h, dropout=self.dr)

    def forward(self, x, x_mark_enc=None, x_dec=None, x_mark_dec=None, mask=None):
        B, L, C = x.shape
        x = self.revin(x, 'norm')
        xi = x.permute(0, 2, 1)

        xf = torch.fft.rfft(xi, dim=2, norm='ortho')
        r, i = xf.real, xf.imag
        r1 = self.f1_r(r) - self.f1_i(i); i1 = self.f1_r(i) + self.f1_i(r)
        r, i = F.gelu(self.f1_ln(r1)), F.gelu(self.f1_ln(i1))
        r2 = self.f2_r(r) - self.f2_i(i); i2 = self.f2_r(i) + self.f2_i(r)
        r, i = F.gelu(self.f2_ln(r2)), F.gelu(self.f2_ln(i2))
        r3 = self.f3_r(r) - self.f3_i(i); i3 = self.f3_r(i) + self.f3_i(r)
        r, i = self.f3_ln(r3), self.f3_ln(i3)
        r = r * torch.sigmoid(self.f_gate_r); i = i * torch.sigmoid(self.f_gate_i)
        xf = torch.fft.irfft(torch.complex(r, i), n=L, dim=2, norm='ortho')
        xf = self.f_post_ln(xf); xf = xf + xi; xf = self.f_post_dr(xf)
        g1 = torch.tanh(self.film1_g(xf)); b1 = self.film1_b(xf)
        g2 = torch.tanh(self.film2_g(xf)); b2 = self.film2_b(xf)
        p_f = self.f_pred(xf)
        xt = self.t_fc1(xi); xt = g1 * xt + b1; xt = self.t_ln1(xt); xt = self.t_a1(xt); xt = self.t_d1(xt)
        xt = self.t_fc2(xt); xt = g2 * xt + b2; xt = self.t_ln2(xt); xt = self.t_a2(xt); xt = self.t_d2(xt)
        xt = xt + xi
        p_tm = self.t_head(xt); p_s1 = self.s1(xi); p_s2 = self.s2(xi)
        w_t = torch.softmax(self.g_time, dim=-1)
        p_t = w_t[:, 0].view(1, C, 1) * p_tm + w_t[:, 1].view(1, C, 1) * p_s1 + w_t[:, 2].view(1, C, 1) * p_s2
        amp_range = 0.1 + 0.4 * (self.pred_len / self.seq_len); amp = torch.tanh(self.phase_amp) * amp_range
        rot = torch.complex(torch.cos(self.phase_adv), torch.sin(self.phase_adv))
        xf_pa = torch.fft.rfft(xi, dim=2, norm='ortho') * (1.0 + amp) * rot
        x_pa = torch.fft.irfft(xf_pa, n=L, dim=2, norm='ortho')
        p_pa = self.phase_linear(x_pa)
        w_f = torch.sigmoid(self.g_freq).view(1, C, 1)
        w_p = torch.sigmoid(self.phase_weight).view(1, C, 1)

        out = w_f * p_f + (1 - w_f) * p_t
        out = out + w_p * p_pa
        out = out + self.xv(xi)                # low-rank cross-variate correction, alpha starts at zero
        out = out.permute(0, 2, 1)
        return self.revin(out, 'denorm')
