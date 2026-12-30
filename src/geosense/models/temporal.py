"""Temporal prediction heads over a sequence of fused vectors (B, T, d) -> logits (B, n_horizons).

Preserves GRUHead, CNNLSTMHead, and SSMHead while adding:
* LSTMHead                - standard LSTM baseline
* CNNGRUHead              - causal/symmetric 1D conv + GRU
* TCNHead                 - strictly causal dilated residual Temporal Convolutional Network
* TransformerTemporalHead - causal-masked TransformerEncoder over time steps
"""
from __future__ import annotations
import torch
import torch.nn.functional as F
from torch import nn


class GRUHead(nn.Module):
    def __init__(self, d, n_out, hidden=64, layers=1, dropout=0.1):
        super().__init__()
        self.gru = nn.GRU(d, hidden, layers, batch_first=True, dropout=dropout if layers > 1 else 0.0)
        self.out = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden, n_out))

    def forward(self, x):
        return self.out(self.gru(x)[0][:, -1])


class LSTMHead(nn.Module):
    def __init__(self, d, n_out, hidden=64, layers=1, dropout=0.1):
        super().__init__()
        self.lstm = nn.LSTM(d, hidden, layers, batch_first=True, dropout=dropout if layers > 1 else 0.0)
        self.out = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden, n_out))

    def forward(self, x):
        return self.out(self.lstm(x)[0][:, -1])


class CNNLSTMHead(nn.Module):
    def __init__(self, d, n_out, channels=64, hidden=64, kernel=3, dropout=0.1):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv1d(d, channels, kernel, padding=kernel // 2), nn.GELU())
        self.lstm = nn.LSTM(channels, hidden, batch_first=True)
        self.out = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden, n_out))

    def forward(self, x):
        return self.out(self.lstm(self.conv(x.transpose(1, 2)).transpose(1, 2))[0][:, -1])


class CNNGRUHead(nn.Module):
    def __init__(self, d, n_out, channels=64, hidden=64, kernel=3, dropout=0.1):
        super().__init__()
        self.pad_left = kernel - 1
        self.conv = nn.Sequential(nn.Conv1d(d, channels, kernel), nn.GELU())
        self.gru = nn.GRU(channels, hidden, batch_first=True)
        self.out = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden, n_out))

    def forward(self, x):
        xc = F.pad(x.transpose(1, 2), (self.pad_left, 0))
        h = self.conv(xc).transpose(1, 2)
        return self.out(self.gru(h)[0][:, -1])


class _CausalTCNBlock(nn.Module):
    def __init__(self, channels: int, kernel: int = 3, dilation: int = 1, dropout: float = 0.1):
        super().__init__()
        self.pad = (kernel - 1) * dilation
        self.conv1 = nn.Conv1d(channels, channels, kernel, dilation=dilation)
        self.conv2 = nn.Conv1d(channels, channels, kernel, dilation=dilation)
        self.norm1 = nn.GroupNorm(1, channels)
        self.norm2 = nn.GroupNorm(1, channels)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        h = F.gelu(self.norm1(self.conv1(F.pad(x, (self.pad, 0)))))
        h = self.drop(h)
        h = F.gelu(self.norm2(self.conv2(F.pad(h, (self.pad, 0)))))
        return x + self.drop(h)


class TCNHead(nn.Module):
    """Strictly causal dilated residual Temporal Convolutional Network."""

    def __init__(self, d, n_out, channels=64, layers=3, kernel=3, dropout=0.1):
        super().__init__()
        self.in_proj = nn.Conv1d(d, channels, 1)
        self.blocks = nn.ModuleList([_CausalTCNBlock(channels, kernel=kernel, dilation=2**i, dropout=dropout) for i in range(layers)])
        self.out = nn.Sequential(nn.Dropout(dropout), nn.Linear(channels, n_out))

    def forward(self, x):
        h = self.in_proj(x.transpose(1, 2))
        for blk in self.blocks:
            h = blk(h)
        return self.out(h[:, :, -1])


class TransformerTemporalHead(nn.Module):
    """Causal-masked TransformerEncoder over temporal steps (B, T, d)."""

    def __init__(self, d, n_out, heads=4, layers=2, max_len=64, dropout=0.1):
        super().__init__()
        self.pos = nn.Parameter(torch.randn(1, max_len, d) * 0.02)
        layer = nn.TransformerEncoderLayer(d, heads, dim_feedforward=2 * d, dropout=dropout, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        self.out = nn.Sequential(nn.Dropout(dropout), nn.Linear(d, n_out))

    def forward(self, x):
        B, T, _ = x.shape
        h = x + self.pos[:, :T, :]
        causal_mask = torch.triu(torch.ones(T, T, dtype=torch.bool, device=x.device), diagonal=1)
        h = self.norm(self.enc(h, mask=causal_mask))
        return self.out(h[:, -1])


class SelectiveSSMBlock(nn.Module):
    def __init__(self, d_model, d_state=8, expand=2, d_conv=3, dt_rank=None):
        super().__init__()
        d_inner = expand * d_model
        dt_rank = dt_rank or max(1, d_model // 8)
        self.d_inner, self.d_state, self.dt_rank, self.d_conv = d_inner, d_state, dt_rank, d_conv
        self.norm = nn.LayerNorm(d_model)
        self.in_proj = nn.Linear(d_model, 2 * d_inner)
        self.conv = nn.Conv1d(d_inner, d_inner, d_conv, groups=d_inner, padding=d_conv - 1)
        self.x_proj = nn.Linear(d_inner, dt_rank + 2 * d_state, bias=False)
        self.dt_proj = nn.Linear(dt_rank, d_inner)
        A = torch.arange(1, d_state + 1, dtype=torch.float32).repeat(d_inner, 1)
        self.A_log = nn.Parameter(torch.log(A))
        self.D = nn.Parameter(torch.ones(d_inner))
        dt = torch.exp(torch.rand(d_inner) * (torch.log(torch.tensor(0.1)) - torch.log(torch.tensor(0.001))) + torch.log(torch.tensor(0.001)))
        with torch.no_grad():
            self.dt_proj.bias.copy_(dt + torch.log(-torch.expm1(-dt)))
        self.out_proj = nn.Linear(d_inner, d_model)

    def forward(self, x):
        B, T, _ = x.shape
        res = x
        xz = self.in_proj(self.norm(x))
        u, z = xz.chunk(2, dim=-1)
        u = F.silu(self.conv(u.transpose(1, 2))[..., :T].transpose(1, 2))
        dt, Bm, Cm = torch.split(self.x_proj(u), [self.dt_rank, self.d_state, self.d_state], dim=-1)
        dt = F.softplus(self.dt_proj(dt))
        A = -torch.exp(self.A_log)
        h = x.new_zeros(B, self.d_inner, self.d_state)
        ys = []
        for t in range(T):
            dA = torch.exp(dt[:, t].unsqueeze(-1) * A)
            dB = dt[:, t].unsqueeze(-1) * Bm[:, t].unsqueeze(1)
            h = dA * h + dB * u[:, t].unsqueeze(-1)
            ys.append((h * Cm[:, t].unsqueeze(1)).sum(-1) + self.D * u[:, t])
        return res + self.out_proj(torch.stack(ys, 1) * F.silu(z))


class SSMHead(nn.Module):
    def __init__(self, d, n_out, layers=2, d_state=8, dropout=0.1):
        super().__init__()
        self.blocks = nn.ModuleList([SelectiveSSMBlock(d, d_state) for _ in range(layers)])
        self.norm = nn.LayerNorm(d)
        self.out = nn.Sequential(nn.Dropout(dropout), nn.Linear(d, n_out))

    def forward(self, x):
        for b in self.blocks:
            x = b(x)
        return self.out(self.norm(x)[:, -1])


HEADS = {
    "gru": GRUHead,
    "lstm": LSTMHead,
    "cnn_lstm": CNNLSTMHead,
    "cnn_gru": CNNGRUHead,
    "tcn": TCNHead,
    "tf_enc": TransformerTemporalHead,
    "ssm": SSMHead,
}
