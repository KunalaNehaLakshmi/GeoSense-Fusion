"""Phase 24 Specialized 64-Beam Power & 2D-LiDAR Architectures + Class-Imbalance Training Utilities."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .temporal import HEADS


class Power64BeamCNNEncoder(nn.Module):
    """Spatial 1D-CNN over 64 mmWave beam channels (B, C_in, 64) -> (B, out)."""

    def __init__(self, in_channels: int = 3, out: int = 48, dropout: float = 0.15):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(in_channels, 32, kernel_size=5, padding=2),
            nn.GroupNorm(4, 32),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(32, 48, kernel_size=5, padding=2),
            nn.GroupNorm(4, 48),
            nn.GELU(),
            nn.MaxPool1d(2),
            nn.Conv1d(48, out, kernel_size=3, padding=1),
            nn.GroupNorm(4, out),
            nn.GELU(),
        )
        self.proj = nn.Sequential(nn.Linear(out * 2, out), nn.LayerNorm(out), nn.GELU())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.net(x)  # (B, out, 32)
        pooled = torch.cat([h.mean(dim=-1), h.max(dim=-1).values], dim=-1)
        return self.proj(pooled)


class Power64BeamAttentionEncoder(nn.Module):
    """Patch-Token Self-Attention encoder over 64 beams (B, C_in, 64) -> (B, out)."""

    def __init__(self, in_channels: int = 3, out: int = 48, patch: int = 4, heads: int = 4, dropout: float = 0.15):
        super().__init__()
        n_tok = 64 // patch
        self.patch_emb = nn.Conv1d(in_channels, out, kernel_size=patch, stride=patch)
        self.pos = nn.Parameter(torch.randn(1, n_tok, out) * 0.02)
        layer = nn.TransformerEncoderLayer(
            out, heads, dim_feedforward=2 * out, dropout=dropout, batch_first=True, norm_first=True
        )
        self.enc = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.patch_emb(x).transpose(1, 2) + self.pos  # (B, n_tok, out)
        return self.norm(self.enc(z)).mean(dim=1)


class Power64HybridPredictor(nn.Module):
    """Combines 64-beam spatial sequence (B, T, C, 64) with causal engineered features (B, T, D_eng)."""

    def __init__(
        self,
        spatial_kind: str = "cnn",
        head_name: str = "gru",
        in_beam_ch: int = 3,
        eng_dim: int = 0,
        d: int = 48,
        n_out: int = 3,
        dropout: float = 0.15,
    ):
        super().__init__()
        if spatial_kind == "attn":
            self.spatial = Power64BeamAttentionEncoder(in_channels=in_beam_ch, out=d, dropout=dropout)
        else:
            self.spatial = Power64BeamCNNEncoder(in_channels=in_beam_ch, out=d, dropout=dropout)
        self.eng_dim = eng_dim
        if eng_dim > 0:
            self.eng_proj = nn.Sequential(nn.Linear(eng_dim, d), nn.LayerNorm(d), nn.GELU(), nn.Dropout(dropout))
            self.combine = nn.Sequential(nn.Linear(2 * d, d), nn.LayerNorm(d), nn.GELU())
        else:
            self.eng_proj = None
            self.combine = None
        self.head = HEADS[head_name](d, n_out, dropout=dropout)

    def forward(self, x_beam: torch.Tensor, x_eng: torch.Tensor | None = None) -> torch.Tensor:
        B, T = x_beam.shape[:2]
        sp = self.spatial(x_beam.reshape(B * T, *x_beam.shape[2:])).reshape(B, T, -1)
        if self.eng_proj is not None and x_eng is not None:
            eg = self.eng_proj(x_eng)
            emb = self.combine(torch.cat([sp, eg], dim=-1))
        else:
            emb = sp
        return self.head(emb)


class BEVSpatialAttention2DLidar(nn.Module):
    """Regularized 2D BEV CNN with spatial attention map over (B, 2, 32, 32) -> (B, out)."""

    def __init__(self, in_channels: int = 2, out: int = 64, dropout: float = 0.15):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, 24, 3, padding=1),
            nn.GroupNorm(4, 24),
            nn.GELU(),
            nn.MaxPool2d(2),
            nn.Dropout2d(dropout * 0.5),
            nn.Conv2d(24, 48, 3, padding=1),
            nn.GroupNorm(4, 48),
            nn.GELU(),
            nn.MaxPool2d(2),
            nn.Conv2d(48, out, 3, padding=1),
            nn.GroupNorm(4, out),
            nn.GELU(),
        )
        self.attn = nn.Conv2d(out, 1, kernel_size=1)
        self.proj = nn.Sequential(nn.Dropout(dropout), nn.Linear(out * 2, out), nn.LayerNorm(out))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f = self.conv(x)  # (B, out, 8, 8)
        w = torch.softmax(self.attn(f).flatten(2), dim=-1).unsqueeze(1)  # (B, 1, 1, 64)
        attn_pool = (f.flatten(2).unsqueeze(1) * w).sum(dim=-1).squeeze(1)
        avg_pool = f.mean(dim=(2, 3))
        return self.proj(torch.cat([attn_pool, avg_pool], dim=-1))


class ClassBalancedBatchSampler:
    """Yields batches with a controlled minimum fraction of positive (future-blockage) windows."""

    def __init__(self, y: np.ndarray, batch_size: int, pos_frac: float = 0.25, seed: int = 0):
        # Positive if any horizon has y == 1
        any_pos = np.nan_to_num(y, nan=0.0).max(axis=1) > 0.5
        self.pos_idx = np.flatnonzero(any_pos)
        self.neg_idx = np.flatnonzero(~any_pos)
        self.batch_size = int(batch_size)
        self.n_pos_per_batch = max(1, min(len(self.pos_idx), int(round(batch_size * pos_frac))))
        self.n_neg_per_batch = max(1, self.batch_size - self.n_pos_per_batch)
        self.n_batches = max(1, (len(y) + self.batch_size - 1) // self.batch_size)
        self.rng = np.random.default_rng(seed)

    def __iter__(self):
        for _ in range(self.n_batches):
            p = self.pos_idx[self.rng.integers(0, len(self.pos_idx), size=self.n_pos_per_batch)] if len(self.pos_idx) else np.empty(0, np.int64)
            n = self.neg_idx[self.rng.integers(0, len(self.neg_idx), size=self.n_neg_per_batch)]
            b = np.concatenate([p, n])
            self.rng.shuffle(b)
            yield b

    def __len__(self) -> int:
        return self.n_batches


def masked_bce_with_options(
    logits: torch.Tensor,
    y: torch.Tensor,
    pos_weight: torch.Tensor,
    focal_gamma: float = 0.0,
    hard_neg_topk_frac: float = 0.0,
) -> torch.Tensor:
    """Masked multi-horizon BCE supporting custom per-horizon pos_weight, focal modulation, and online hard-negative mining."""
    mask = ~torch.isnan(y)
    if not mask.any():
        return logits.sum() * 0.0
    yt = torch.nan_to_num(y, nan=0.0).clamp(0.0, 1.0)
    bce = F.binary_cross_entropy_with_logits(logits, yt, reduction="none")
    w = torch.where(yt > 0.5, pos_weight.view(1, -1), torch.ones_like(bce))
    if focal_gamma > 0.0:
        pt = torch.where(yt > 0.5, torch.sigmoid(logits), 1.0 - torch.sigmoid(logits))
        w = w * ((1.0 - pt.clamp(1e-6, 1.0 - 1e-6)) ** focal_gamma)

    loss_mat = bce * w
    if hard_neg_topk_frac > 0.0:
        # Upweight hardest negative predictions inside each batch while preserving positives
        is_neg = mask & (yt < 0.5)
        pos_loss = (loss_mat * (mask & (yt >= 0.5)).to(loss_mat.dtype)).sum()
        neg_losses = loss_mat[is_neg]
        if neg_losses.numel() > 0:
            k = max(1, int(neg_losses.numel() * hard_neg_topk_frac))
            hard_vals, _ = torch.topk(neg_losses, k=k, largest=True)
            denom = (mask & (yt >= 0.5)).sum() + k
            return (pos_loss + hard_vals.sum()) / denom.clamp(min=1)
    return (loss_mat * mask.to(loss_mat.dtype)).sum() / mask.sum().clamp(min=1)
