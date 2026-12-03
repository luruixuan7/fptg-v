import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class Model(nn.Module):
    """MixLinear: Time-Frequency Dual-Domain Linear Model (ICLR 2026)"""
    def __init__(self, configs):
        super(Model, self).__init__()
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.enc_in = configs.enc_in
        self.period_len = getattr(configs, 'period_len', 24)
        self.alpha = getattr(configs, 'alpha', 0.5)

        self.kernel = self.period_len
        self.seg_num_x = math.ceil(self.seq_len / self.period_len)
        self.seg_num_y = math.ceil(self.pred_len / self.period_len)
        self.lpf = min(getattr(configs, 'lpf', 15), self.seg_num_x)

        self.sqrt_seg_num_x = math.ceil(math.sqrt(self.seq_len / self.period_len))
        self.sqrt_seg_num_y = math.ceil(math.sqrt(self.pred_len / self.period_len))

        # TLinear (time domain)
        self.TLinear1 = nn.Linear(self.sqrt_seg_num_x, self.sqrt_seg_num_y, bias=False)
        self.TLinear2 = nn.Linear(self.sqrt_seg_num_x, self.sqrt_seg_num_y, bias=False)

        # Conv1D preprocessing
        self.conv1d = nn.Conv1d(in_channels=1, out_channels=1,
                                kernel_size=self.kernel + 1,
                                stride=1, padding=int(self.kernel / 2),
                                padding_mode='zeros', bias=False)

        # FLinear (frequency domain)
        self.FLinear1 = nn.Linear(self.lpf, 2, bias=False).to(torch.cfloat)
        self.FLinear2 = nn.Linear(2, self.seg_num_y, bias=False).to(torch.cfloat)

    def forward(self, x, x_mark_enc=None, x_dec=None, x_mark_dec=None, mask=None):
        batch_size = x.shape[0]
        seq_mean = torch.mean(x, dim=1).unsqueeze(1)
        x = (x - seq_mean).permute(0, 2, 1)

        # Conv1D
        x = self.conv1d(x.reshape(-1, 1, self.seq_len)).reshape(-1, self.enc_in, self.seq_len) + x

        # Reshape into segments: (B, C, period_len, seg_num_x)
        x = x.reshape(batch_size, self.enc_in, -1, self.period_len).permute(0, 1, 3, 2)

        # === Time Domain ===
        x_o = F.pad(x, (0, self.sqrt_seg_num_x ** 2 - x.shape[-1], 0, 0, 0, 0))
        x_o = x_o.reshape(batch_size, self.enc_in, self.period_len,
                          self.sqrt_seg_num_x, self.sqrt_seg_num_x)
        x_o = self.TLinear1(x_o).permute(0, 1, 2, 4, 3)
        x_t = self.TLinear2(x_o).permute(0, 1, 2, 4, 3)
        x_t = x_t.reshape(batch_size, self.enc_in, self.period_len, -1).permute(0, 1, 3, 2)
        x_t = x_t.reshape(batch_size, self.enc_in, -1).permute(0, 2, 1)

        # === Frequency Domain ===
        x_fft = torch.fft.fft(x, dim=3)[:, :, :, :self.lpf]
        x_fft = self.FLinear1(x_fft)
        x_fft = self.FLinear2(x_fft).reshape(batch_size, self.enc_in, self.period_len, -1)
        x_rfft = torch.fft.ifft(x_fft, dim=3).float()
        x_f = x_rfft.permute(0, 1, 3, 2).reshape(batch_size, self.enc_in, -1).permute(0, 2, 1)

        # === Mix ===
        x = x_t[:, :self.pred_len, :] * self.alpha + x_f[:, :self.pred_len, :] * (1 - self.alpha) + seq_mean
        return x
