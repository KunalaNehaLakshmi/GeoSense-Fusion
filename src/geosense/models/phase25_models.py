"""Phase 25 Specialized Neural Architectures, Decision Policies, and Imbalance Losses.

Includes:
- Power-64 variants: PerBeamTemporalCNN, ResDilatedPower64TCN, BeamGroupAttentionTCN, ResPower64SSM
- Camera multiscale temporal model: MultiScaleCameraNet
- 2D LiDAR BEV corridor/motion-delta encoder: BEVCorridorCNNPredictor
- ALL11 & MM6 missing-modality-aware Reliability & Residual Fusion: ReliabilityResidualFusion
- Asymmetric Loss + Causal Hysteresis Confirm Policy for FA/min reduction
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .temporal import HEADS, SSMHead, TCNHead


class _ResTCNBlock(nn.Module):
    def __init__(self, channels: int, kernel: int = 3, dilation: int = 1, dropout: float = 0.15):
        super().__init__()
        self.pad = (kernel - 1) * dilation
        self.c1 = nn.Conv1d(channels, channels, kernel, dilation=dilation)
        self.c2 = nn.Conv1d(channels, channels, kernel, dilation=dilation)
        self.n1 = nn.GroupNorm(4, channels)
        self.n2 = nn.GroupNorm(4, channels)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.n1(self.c1(F.pad(x, (self.pad, 0)))))
        h = self.drop(h)
        h = F.gelu(self.n2(self.c2(F.pad(h, (self.pad, 0)))))
        return x + self.drop(h)


class ResDilatedTCNHead(nn.Module):
    """Multi-scale dilated residual causal TCN (dilations 1, 2, 4) with multi-tap aggregation."""

    def __init__(self, d: int, n_out: int, channels: int = 64, dropout: float = 0.2):
        super().__init__()
        self.in_proj = nn.Conv1d(d, channels, 1)
        self.b1 = _ResTCNBlock(channels, kernel=3, dilation=1, dropout=dropout)
        self.b2 = _ResTCNBlock(channels, kernel=3, dilation=2, dropout=dropout)
        self.b3 = _ResTCNBlock(channels, kernel=3, dilation=4, dropout=dropout)
        self.norm = nn.LayerNorm(channels * 2)
        self.out = nn.Sequential(nn.Dropout(dropout), nn.Linear(channels * 2, n_out))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h0 = self.in_proj(x.transpose(1, 2))
        h1 = self.b1(h0)
        h2 = self.b2(h1)
        h3 = self.b3(h2)
        # Concatenate multi-scale last step (local b1 + long-range b3)
        feat = self.norm(torch.cat([h1[:, :, -1], h3[:, :, -1]], dim=-1))
        return self.out(feat)


class ResBeam64SpatialEncoder(nn.Module):
    """Residual 1D spatial CNN preserving local adjacent-beam Fresnel patterns across 64 beams."""

    def __init__(self, in_channels: int = 5, out: int = 48, dropout: float = 0.15):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv1d(in_channels, 32, kernel_size=5, padding=2), nn.GroupNorm(4, 32), nn.GELU())
        self.res1 = nn.Sequential(nn.Conv1d(32, 32, kernel_size=3, padding=1), nn.GroupNorm(4, 32), nn.GELU(), nn.Dropout(dropout), nn.Conv1d(32, 32, kernel_size=3, padding=1), nn.GroupNorm(4, 32))
        self.down = nn.Sequential(nn.Conv1d(32, out, kernel_size=5, stride=2, padding=2), nn.GroupNorm(4, out), nn.GELU(), nn.Dropout(dropout))
        self.res2 = nn.Sequential(nn.Conv1d(out, out, kernel_size=3, padding=1), nn.GroupNorm(4, out), nn.GELU(), nn.Conv1d(out, out, kernel_size=3, padding=1), nn.GroupNorm(4, out))
        self.head = nn.Sequential(nn.Linear(out * 2, out), nn.LayerNorm(out), nn.GELU())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stem(x)
        h = F.gelu(h + self.res1(h))
        h = self.down(h)
        h = F.gelu(h + self.res2(h))
        return self.head(torch.cat([h.mean(dim=-1), h.max(dim=-1).values], dim=-1))


class PerBeamTemporalCNN(nn.Module):
    """Applies causal temporal 1D convolution per-beam BEFORE spatial 64-beam pooling & TCN."""

    def __init__(self, in_beam_ch: int = 5, eng_dim: int = 25, d: int = 48, n_out: int = 3, dropout: float = 0.2):
        super().__init__()
        # Causal per-beam temporal filter over T=10 steps: input reshaped (B*64, C, T)
        self.temp_conv1 = nn.Conv1d(in_beam_ch, 16, kernel_size=3)
        self.temp_norm = nn.GroupNorm(4, 16)
        self.temp_conv2 = nn.Conv1d(16, 24, kernel_size=3)
        self.spatial = ResBeam64SpatialEncoder(in_channels=24, out=d, dropout=dropout)
        if eng_dim > 0:
            self.eng_proj = nn.Sequential(nn.Linear(eng_dim, d), nn.LayerNorm(d), nn.GELU(), nn.Dropout(dropout))
            self.combine = nn.Sequential(nn.Linear(2 * d, d), nn.LayerNorm(d), nn.GELU())
        else:
            self.eng_proj = self.combine = None
        self.head = ResDilatedTCNHead(d, n_out, channels=64, dropout=dropout)

    def forward(self, x_beam: torch.Tensor, x_eng: torch.Tensor | None = None) -> torch.Tensor:
        B, T, C, N = x_beam.shape
        # Causal temporal convolution per beam
        xb = x_beam.permute(0, 3, 2, 1).reshape(B * N, C, T)  # (B*64, C, T)
        hb = F.gelu(self.temp_norm(self.temp_conv1(F.pad(xb, (2, 0)))))
        hb = F.gelu(self.temp_conv2(F.pad(hb, (2, 0))))  # (B*64, 24, T)
        hb = hb.reshape(B, N, 24, T).permute(0, 3, 2, 1)  # (B, T, 24, 64)
        sp = self.spatial(hb.reshape(B * T, 24, N)).reshape(B, T, -1)
        if self.eng_proj is not None and x_eng is not None:
            emb = self.combine(torch.cat([sp, self.eng_proj(x_eng)], dim=-1))
        else:
            emb = sp
        return self.head(emb)


class BeamGroupAttentionTCN(nn.Module):
    """Temporal Conv followed by 8-group Beam-Group Self-Attention + Residual Dilated TCN."""

    def __init__(self, in_beam_ch: int = 5, eng_dim: int = 25, d: int = 48, n_out: int = 3, dropout: float = 0.2):
        super().__init__()
        self.temp_stem = nn.Conv1d(in_beam_ch * 64, 64 * 4, kernel_size=3, groups=64)  # per-beam temporal filter
        self.group_embed = nn.Conv1d(4, d, kernel_size=8, stride=8)  # 64 beams -> 8 groups of 8 beams
        self.pos = nn.Parameter(torch.randn(1, 8, d) * 0.02)
        layer = nn.TransformerEncoderLayer(d, nhead=4, dim_feedforward=2 * d, dropout=dropout, batch_first=True, norm_first=True)
        self.attn = nn.TransformerEncoder(layer, num_layers=1, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        if eng_dim > 0:
            self.eng_proj = nn.Sequential(nn.Linear(eng_dim, d), nn.LayerNorm(d), nn.GELU(), nn.Dropout(dropout))
            self.combine = nn.Sequential(nn.Linear(2 * d, d), nn.LayerNorm(d), nn.GELU())
        else:
            self.eng_proj = self.combine = None
        self.head = ResDilatedTCNHead(d, n_out, channels=64, dropout=dropout)

    def forward(self, x_beam: torch.Tensor, x_eng: torch.Tensor | None = None) -> torch.Tensor:
        B, T, C, N = x_beam.shape
        # Per-beam causal temporal conv
        xf = x_beam.permute(0, 3, 2, 1).reshape(B, N * C, T)
        ht = F.gelu(self.temp_stem(F.pad(xf, (2, 0))))  # (B, 64*4, T)
        ht = ht.reshape(B, N, 4, T).permute(0, 3, 2, 1).reshape(B * T, 4, N)  # (B*T, 4, 64)
        tokens = self.group_embed(ht).transpose(1, 2) + self.pos  # (B*T, 8, d)
        sp = self.norm(self.attn(tokens)).mean(dim=1).reshape(B, T, -1)
        if self.eng_proj is not None and x_eng is not None:
            emb = self.combine(torch.cat([sp, self.eng_proj(x_eng)], dim=-1))
        else:
            emb = sp
        return self.head(emb)


class Power64ResNetPredictor(nn.Module):
    """Residual 64-beam spatial CNN + optional engineered features + configurable temporal head."""

    def __init__(self, in_beam_ch: int = 5, eng_dim: int = 25, head_kind: str = "res_tcn", d: int = 48, n_out: int = 3, dropout: float = 0.2):
        super().__init__()
        self.spatial = ResBeam64SpatialEncoder(in_channels=in_beam_ch, out=d, dropout=dropout)
        if eng_dim > 0:
            self.eng_proj = nn.Sequential(nn.Linear(eng_dim, d), nn.LayerNorm(d), nn.GELU(), nn.Dropout(dropout))
            self.combine = nn.Sequential(nn.Linear(2 * d, d), nn.LayerNorm(d), nn.GELU())
        else:
            self.eng_proj = self.combine = None
        if head_kind == "res_tcn":
            self.head = ResDilatedTCNHead(d, n_out, channels=64, dropout=dropout)
        elif head_kind == "ssm":
            self.head = SSMHead(d, n_out, layers=2, d_state=8, dropout=dropout)
        elif head_kind in HEADS:
            self.head = HEADS[head_kind](d, n_out, dropout=dropout)
        else:
            raise ValueError(head_kind)

    def forward(self, x_beam: torch.Tensor, x_eng: torch.Tensor | None = None) -> torch.Tensor:
        B, T = x_beam.shape[:2]
        sp = self.spatial(x_beam.reshape(B * T, *x_beam.shape[2:])).reshape(B, T, -1)
        if self.eng_proj is not None and x_eng is not None:
            emb = self.combine(torch.cat([sp, self.eng_proj(x_eng)], dim=-1))
        else:
            emb = sp
        return self.head(emb)


class MultiScaleCameraNet(nn.Module):
    """Multi-scale causal 1D Conv (k=1,3,5) + compact Temporal Attention / TCN for Vision-only sequences."""

    def __init__(self, in_dim: int, d: int = 48, n_out: int = 3, head_kind: str = "attn", dropout: float = 0.2):
        super().__init__()
        self.in_proj = nn.Sequential(nn.Linear(in_dim, d), nn.LayerNorm(d), nn.GELU(), nn.Dropout(dropout))
        c = d // 3
        self.c1 = nn.Conv1d(d, c, kernel_size=1)
        self.c3 = nn.Conv1d(d, c, kernel_size=3)
        self.c5 = nn.Conv1d(d, d - 2 * c, kernel_size=5)
        self.norm = nn.LayerNorm(d)
        if head_kind == "attn":
            self.attn = nn.MultiheadAttention(d, num_heads=4, dropout=dropout, batch_first=True)
            self.out = nn.Sequential(nn.LayerNorm(d * 2), nn.Dropout(dropout), nn.Linear(d * 2, n_out))
            self.head = None
        else:
            self.attn = None
            self.head = ResDilatedTCNHead(d, n_out, channels=64, dropout=dropout) if head_kind == "res_tcn" else HEADS[head_kind](d, n_out, dropout=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, _ = x.shape
        h = self.in_proj(x).transpose(1, 2)  # (B, d, T)
        m1 = self.c1(h)
        m3 = self.c3(F.pad(h, (2, 0)))
        m5 = self.c5(F.pad(h, (4, 0)))
        ms = self.norm(F.gelu(torch.cat([m1, m3, m5], dim=1)).transpose(1, 2) + h.transpose(1, 2))
        if self.head is not None:
            return self.head(ms)
        causal_mask = torch.triu(torch.ones(T, T, dtype=torch.bool, device=x.device), diagonal=1)
        att_out, _ = self.attn(ms, ms, ms, attn_mask=causal_mask, need_weights=False)
        return self.out(torch.cat([ms[:, -1], att_out[:, -1]], dim=-1))


class BEVCorridorCNNPredictor(nn.Module):
    """2D LiDAR BEV CNN with causal motion-delta + fixed centered corridor prior + GRU/TCN head.

    Takes standard (B, T, 2, 32, 32) BEV [raw, scr] and constructs strictly causal delta |scr_t - scr_{t-1}|
    plus centered radial/corridor grid on the fly (zero extra storage cost).
    """

    def __init__(self, out: int = 64, n_out: int = 3, head_kind: str = "gru", res_blocks: bool = False, dropout: float = 0.15):
        super().__init__()
        # Build static spatial radial prior (1, 1, 32, 32): proximity to center / sensor
        g = torch.linspace(-1.0, 1.0, 32)
        yy, xx = torch.meshgrid(g, g, indexing="ij")
        corridor = torch.exp(-(xx**2 + yy**2) * 2.5).unsqueeze(0).unsqueeze(0)
        self.register_buffer("corridor_map", corridor)
        self.net = nn.Sequential(
            nn.Conv2d(4, 24, 3, padding=1),
            nn.GroupNorm(4, 24) if res_blocks else nn.Identity(),
            nn.GELU(),
            nn.MaxPool2d(2),
            nn.Conv2d(24, 48, 3, padding=1),
            nn.GroupNorm(4, 48) if res_blocks else nn.Identity(),
            nn.GELU(),
            nn.MaxPool2d(2),
            nn.Conv2d(48, out, 3, padding=1),
            nn.GELU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(dropout),
        )
        self.head = ResDilatedTCNHead(out, n_out, channels=64, dropout=dropout) if head_kind == "res_tcn" else HEADS[head_kind](out, n_out, dropout=dropout)

    def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
        B, T, C, H, W = x_seq.shape
        delta = torch.zeros_like(x_seq[:, :, 1:2])
        if T > 1:
            delta[:, 1:] = torch.abs(x_seq[:, 1:, 1:2] - x_seq[:, :-1, 1:2])
        corr = self.corridor_map.expand(B, T, 1, H, W)
        x4 = torch.cat([x_seq, delta, corr], dim=2)  # (B, T, 4, 32, 32)
        emb = self.net(x4.reshape(B * T, 4, H, W)).reshape(B, T, -1)
        return self.head(emb)


class ReliabilityResidualFusion(nn.Module):
    """Missing-modality-safe residual fusion: base primary anchor + gated auxiliary modality residuals.

    When auxiliary modalities are unavailable (avail == 0), their gated logits/embeddings collapse
    identically to 0, guaranteeing zero contamination of the standalone primary predictor.
    """

    def __init__(self, primary_name: str, mod_dims: dict[str, int], d: int = 48, n_out: int = 3, dropout: float = 0.2):
        super().__init__()
        self.primary_name = primary_name
        self.names = list(mod_dims.keys())
        self.aux_names = [n for n in self.names if n != primary_name]

        # Modality-specific temporal encoders (no shared early projection blur)
        self.encoders = nn.ModuleDict({
            n: nn.Sequential(nn.Linear(dim, d), nn.LayerNorm(d), nn.GELU(), nn.Dropout(dropout))
            for n, dim in mod_dims.items()
        })
        self.temp_heads = nn.ModuleDict({
            n: TCNHead(d, d, channels=d, layers=3, kernel=3, dropout=dropout)
            for n in self.names
        })
        self.primary_out = nn.Linear(d, n_out)
        self.aux_heads = nn.ModuleDict({
            n: nn.Linear(d * 2, n_out) for n in self.aux_names
        })
        self.aux_conf = nn.ModuleDict({
            n: nn.Sequential(nn.Linear(d * 2 + 1, d // 2), nn.GELU(), nn.Linear(d // 2, n_out))
            for n in self.aux_names
        })

    def forward(self, x: dict[str, torch.Tensor], avail: torch.Tensor) -> torch.Tensor:
        idx_map = {n: i for i, n in enumerate(self.names)}
        ip = idx_map[self.primary_name]
        av_p = avail[:, :, ip : ip + 1]
        hp = self.temp_heads[self.primary_name](self.encoders[self.primary_name](x[self.primary_name] * av_p))
        logit = self.primary_out(hp) * avail[:, -1, ip : ip + 1]

        for n in self.aux_names:
            ia = idx_map[n]
            av_a = avail[:, :, ia : ia + 1]
            av_last = avail[:, -1, ia : ia + 1]  # (B, 1)
            ha = self.temp_heads[n](self.encoders[n](x[n] * av_a))
            pair = torch.cat([hp, ha], dim=-1)
            delta = self.aux_heads[n](pair)
            gate = torch.sigmoid(self.aux_conf[n](torch.cat([pair, av_last], dim=-1)))
            logit = logit + av_last * gate * delta
        return logit


def asymmetric_loss_masked(
    logits: torch.Tensor,
    y: torch.Tensor,
    gamma_neg: float = 3.0,
    gamma_pos: float = 0.0,
    clip_neg: float = 0.05,
) -> torch.Tensor:
    """Ridnik et al. Asymmetric Loss for imbalanced multi-horizon prediction with NaN masking."""
    mask = ~torch.isnan(y)
    if not mask.any():
        return logits.sum() * 0.0
    yt = torch.nan_to_num(y, nan=0.0).clamp(0.0, 1.0)
    xs_pos = torch.sigmoid(logits)
    xs_neg = 1.0 - xs_pos
    if clip_neg > 0:
        xs_neg = (xs_neg + clip_neg).clamp(max=1.0)
    los_pos = yt * torch.log(xs_pos.clamp(min=1e-7))
    los_neg = (1.0 - yt) * torch.log(xs_neg.clamp(min=1e-7))
    loss = -(los_pos + los_neg)
    if gamma_neg > 0 or gamma_pos > 0:
        pt0 = xs_pos * yt
        pt1 = xs_neg * (1.0 - yt)
        pt = pt0 + pt1
        one_sided_gamma = gamma_pos * yt + gamma_neg * (1.0 - yt)
        loss = loss * torch.pow(1.0 - pt, one_sided_gamma)
    return (loss * mask.to(loss.dtype)).sum() / mask.sum().clamp(min=1)


def hysteresis_confirm_risk(
    probs: np.ndarray,
    ema_alpha: float = 0.70,
    enter_thr: float = 0.45,
    exit_thr: float = 0.25,
    confirm_steps: int = 2,
    min_hold_steps: int = 1,
) -> np.ndarray:
    """Causal hysteresis + consecutive-frame confirmation policy to suppress transient false alarms."""
    p = np.asarray(probs, dtype=float)
    n = len(p)
    out = np.zeros(n, dtype=float)
    ema = 0.0
    pos_streak = 0
    active = False
    hold = 0
    for i in range(n):
        ema = p[i] if i == 0 else (ema_alpha * p[i] + (1.0 - ema_alpha) * ema)
        if ema >= enter_thr:
            pos_streak += 1
        elif ema < exit_thr:
            pos_streak = 0

        if not active:
            if pos_streak >= confirm_steps:
                active = True
                hold = min_hold_steps
        else:
            if ema < exit_thr and hold <= 0:
                active = False
            else:
                hold = max(0, hold - 1)
        out[i] = max(ema, enter_thr) if active else min(ema, enter_thr * 0.5)
    return out
