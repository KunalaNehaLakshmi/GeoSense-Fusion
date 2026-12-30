"""Phase 3: Per-Object Track Trajectory Models & Geometry-Aware Multimodal Fusion.

Implements all 7 trajectory model variants for identical-window comparison:
1. FrameSummaryGRU            (existing frame-level summary GRU)
2. PerObjectTemporalGRU       (shared GRU per track slot -> masked noisy-OR / max pooling)
3. PerObjectCausalTCN         (shared causal dilated TCN per track -> masked pooling)
4. LightweightTrajTransformer (causal self-attention across time + object attention pooling)
5. ObjectSetTemporalEncoder   (frame-wise DeepSets pooling across masked objects -> GRU)
6. GeomAwareTrajectoryTCN     (per-object causal TCN + explicit LOS risk bias Noisy-OR head)
7. GeomAwareMultiObjectFusion (fuses GeomAwareTrajectoryTCN + Gated global Vision/LOS + Power + LiDAR2D)

Every architecture cleanly masks empty object slots (`obj_mask = x_obj[..., 0] > 0.5`),
handles 0-object frames cleanly without NaN, and respects strict causality.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .fusion import GatedFusion


class _CausalConv1d(nn.Module):
    def __init__(self, c_in: int, c_out: int, k: int = 3, dilation: int = 1):
        super().__init__()
        self.pad = (k - 1) * dilation
        self.conv = nn.Conv1d(c_in, c_out, k, dilation=dilation)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, T)
        return self.conv(F.pad(x, (self.pad, 0)))


class _ResCausalBlock(nn.Module):
    def __init__(self, d: int, dilation: int = 1, dropout: float = 0.15):
        super().__init__()
        self.c1 = _CausalConv1d(d, d, 3, dilation=dilation)
        self.n1 = nn.LayerNorm(d)
        self.c2 = _CausalConv1d(d, d, 3, dilation=dilation)
        self.n2 = nn.LayerNorm(d)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, D)
        h = F.gelu(self.n1(self.c1(x.transpose(1, 2)).transpose(1, 2)))
        h = self.drop(h)
        h = self.n2(self.c2(h.transpose(1, 2)).transpose(1, 2))
        return F.gelu(x + self.drop(h))


def _masked_noisy_or_logits(obj_logits: torch.Tensor, obj_valid: torch.Tensor, prior_bias: torch.Tensor) -> torch.Tensor:
    """Noisy-OR aggregation over K object risk logits `(B, K, H)` with slot validity mask `(B, K)`.

    Handles empty-object frames (`obj_valid.sum(dim=1) == 0`) cleanly by returning `prior_bias`.
    """
    p_obj = torch.sigmoid(obj_logits) * obj_valid.unsqueeze(-1).to(obj_logits.dtype)
    # Clamped away from 1.0 in log1p for fp16 numerical stability
    log_not = torch.log1p(-torch.clamp(p_obj, 0.0, 0.9995)).sum(dim=1)  # (B, H) <= 0
    p_any = torch.clamp(1.0 - torch.exp(log_not), 1e-5, 1.0 - 1e-5)
    # Combine Noisy-OR logit when >=1 object present with learned baseline prior when 0 objects exist
    has_obj = (obj_valid.sum(dim=1, keepdim=True) > 0.5).to(obj_logits.dtype)
    or_logit = torch.log(p_any) - torch.log1p(-p_any)
    return has_obj * (or_logit + 0.25 * prior_bias) + (1.0 - has_obj) * prior_bias


class FrameSummaryGRU(nn.Module):
    """Variant 1: Baseline frame-level summary GRU over `(B, T, F_frame)`."""

    def __init__(self, f_frame: int, d: int = 48, n_horizons: int = 3, dropout: float = 0.2):
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(f_frame, d), nn.LayerNorm(d), nn.GELU(), nn.Dropout(dropout))
        self.gru = nn.GRU(d, d, batch_first=True)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(d, n_horizons))

    def forward(self, x_obj: torch.Tensor, x_frame: torch.Tensor) -> torch.Tensor:
        h, _ = self.gru(self.proj(x_frame))
        return self.head(h[:, -1])


class PerObjectTemporalGRU(nn.Module):
    """Variant 2: Shared GRU per track slot -> Noisy-OR pooling over active objects + empty prior."""

    def __init__(self, f_obj: int, f_frame: int, d: int = 48, n_horizons: int = 3, dropout: float = 0.2):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(f_obj, d), nn.LayerNorm(d), nn.GELU(), nn.Dropout(dropout))
        self.gru = nn.GRU(d, d, batch_first=True)
        self.obj_head = nn.Linear(d, n_horizons)
        self.prior_head = nn.Sequential(nn.Linear(f_frame, d // 2), nn.GELU(), nn.Linear(d // 2, n_horizons))

    def forward(self, x_obj: torch.Tensor, x_frame: torch.Tensor) -> torch.Tensor:
        # x_obj: (B, T, K, F_obj)
        b, t, k, f = x_obj.shape
        valid_cur = (x_obj[:, -1, :, 0] > 0.5).to(x_obj.dtype)  # (B, K)
        h_seq = self.enc(x_obj.permute(0, 2, 1, 3).reshape(b * k, t, f))
        h, _ = self.gru(h_seq)
        obj_logits = self.obj_head(h[:, -1]).view(b, k, -1)
        prior = self.prior_head(x_frame[:, -1])
        return _masked_noisy_or_logits(obj_logits, valid_cur, prior)


class PerObjectCausalTCN(nn.Module):
    """Variant 3: Shared causal dilated TCN per track slot -> masked Noisy-OR pooling."""

    def __init__(self, f_obj: int, f_frame: int, d: int = 48, n_horizons: int = 3, dropout: float = 0.2):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(f_obj, d), nn.LayerNorm(d), nn.GELU(), nn.Dropout(dropout))
        self.b1 = _ResCausalBlock(d, dilation=1, dropout=dropout)
        self.b2 = _ResCausalBlock(d, dilation=2, dropout=dropout)
        self.obj_head = nn.Linear(d, n_horizons)
        self.prior_head = nn.Sequential(nn.Linear(f_frame, d // 2), nn.GELU(), nn.Linear(d // 2, n_horizons))

    def forward(self, x_obj: torch.Tensor, x_frame: torch.Tensor) -> torch.Tensor:
        b, t, k, f = x_obj.shape
        valid_cur = (x_obj[:, -1, :, 0] > 0.5).to(x_obj.dtype)
        h = self.enc(x_obj.permute(0, 2, 1, 3).reshape(b * k, t, f))
        h = self.b2(self.b1(h))
        obj_logits = self.obj_head(h[:, -1]).view(b, k, -1)
        prior = self.prior_head(x_frame[:, -1])
        return _masked_noisy_or_logits(obj_logits, valid_cur, prior)


class LightweightTrajTransformer(nn.Module):
    """Variant 4: Causal self-attention over object trajectory history + masked slot attention."""

    def __init__(self, f_obj: int, f_frame: int, d: int = 48, n_horizons: int = 3, dropout: float = 0.2):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(f_obj, d), nn.LayerNorm(d), nn.GELU())
        layer = nn.TransformerEncoderLayer(d_model=d, nhead=4, dim_feedforward=d * 2, dropout=dropout, batch_first=True, norm_first=True)
        self.tf = nn.TransformerEncoder(layer, num_layers=2)
        self.slot_attn = nn.Linear(d, 1)
        self.ctx_enc = nn.Sequential(nn.Linear(f_frame, d), nn.GELU())
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(d * 2, n_horizons))

    def forward(self, x_obj: torch.Tensor, x_frame: torch.Tensor) -> torch.Tensor:
        b, t, k, f = x_obj.shape
        valid_cur = x_obj[:, -1, :, 0] > 0.5  # (B, K)
        h = self.enc(x_obj.permute(0, 2, 1, 3).reshape(b * k, t, f))
        # Causal attention mask (T, T): future tokens masked with -inf
        mask = torch.triu(torch.full((t, t), float("-inf"), device=x_obj.device, dtype=h.dtype), diagonal=1)
        h = self.tf(h, mask=mask)[:, -1].view(b, k, -1)  # (B, K, D)
        scores = self.slot_attn(h).squeeze(-1)  # (B, K)
        scores = scores.masked_fill(~valid_cur, -1e4)
        w = torch.softmax(scores, dim=1) * valid_cur.to(h.dtype)
        pooled = (h * w.unsqueeze(-1)).sum(dim=1)
        ctx = self.ctx_enc(x_frame[:, -1])
        return self.head(torch.cat([pooled, ctx], dim=-1))


class ObjectSetTemporalEncoder(nn.Module):
    """Variant 5: DeepSets object pooling at every frame -> temporal GRU over pooled embeddings."""

    def __init__(self, f_obj: int, f_frame: int, d: int = 48, n_horizons: int = 3, dropout: float = 0.2):
        super().__init__()
        self.phi = nn.Sequential(nn.Linear(f_obj, d), nn.LayerNorm(d), nn.GELU(), nn.Dropout(dropout))
        self.frame_enc = nn.Sequential(nn.Linear(d * 2 + f_frame, d), nn.LayerNorm(d), nn.GELU())
        self.gru = nn.GRU(d, d, batch_first=True)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(d, n_horizons))

    def forward(self, x_obj: torch.Tensor, x_frame: torch.Tensor) -> torch.Tensor:
        mask = (x_obj[..., 0:1] > 0.5).to(x_obj.dtype)  # (B, T, K, 1)
        phi = self.phi(x_obj) * mask
        denom = mask.sum(dim=2).clamp(min=1.0)
        mean_pool = phi.sum(dim=2) / denom
        # Masked max pool (zero when no object present)
        has_any = (mask.sum(dim=2) > 0.5).to(x_obj.dtype)
        max_pool = phi.masked_fill(mask < 0.5, -1e4).max(dim=2).values * has_any
        seq = self.frame_enc(torch.cat([mean_pool, max_pool, x_frame], dim=-1))
        h, _ = self.gru(seq)
        return self.head(h[:, -1])


class GeomAwareTrajectoryTCN(nn.Module):
    """Variant 6: Causal TCN over object kinematics + explicit geometric risk prior inside Noisy-OR pooling."""

    def __init__(self, f_obj: int, f_frame: int, d: int = 48, n_horizons: int = 3, dropout: float = 0.2):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(f_obj, d), nn.LayerNorm(d), nn.GELU(), nn.Dropout(dropout))
        self.b1 = _ResCausalBlock(d, dilation=1, dropout=dropout)
        self.b2 = _ResCausalBlock(d, dilation=2, dropout=dropout)
        self.b3 = _ResCausalBlock(d, dilation=4, dropout=dropout)
        self.obj_head = nn.Linear(d, n_horizons)
        # Learnable calibration weight for explicit image-space LOS geom_risk_proxy (last col index 26)
        self.geom_scale = nn.Parameter(torch.full((n_horizons,), 0.5))
        self.ctx_tcn1 = _ResCausalBlock(d, dilation=1, dropout=dropout)
        self.ctx_proj = nn.Sequential(nn.Linear(f_frame, d), nn.LayerNorm(d), nn.GELU())
        self.ctx_head = nn.Linear(d, n_horizons)

    def encode_features(self, x_obj: torch.Tensor, x_frame: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(logits, pooled_embedding)` so GeomAwareMultiObjectFusion can fuse cleanly."""
        b, t, k, f = x_obj.shape
        valid_cur = (x_obj[:, -1, :, 0] > 0.5).to(x_obj.dtype)
        h = self.enc(x_obj.permute(0, 2, 1, 3).reshape(b * k, t, f))
        h = self.b3(self.b2(self.b1(h)))
        h_last = h[:, -1].view(b, k, -1)
        geom_proxy = x_obj[:, -1, :, -1:].clamp(0.0, 1.0)
        obj_logits = self.obj_head(h_last) + self.geom_scale.view(1, 1, -1) * (geom_proxy - 0.25)

        ctx = self.ctx_tcn1(self.ctx_proj(x_frame))[:, -1]
        prior = self.ctx_head(ctx)
        logits = _masked_noisy_or_logits(obj_logits, valid_cur, prior)

        # Masked max + mean object embedding pooled with ctx
        mask_k = valid_cur.unsqueeze(-1)
        obj_pool = (h_last * mask_k).max(dim=1).values * (valid_cur.sum(dim=1, keepdim=True) > 0.5).to(h.dtype)
        emb = 0.5 * (obj_pool + ctx)
        return logits, emb

    def forward(self, x_obj: torch.Tensor, x_frame: torch.Tensor) -> torch.Tensor:
        logits, _ = self.encode_features(x_obj, x_frame)
        return logits


class GeomAwareMultiObjectFusion(nn.Module):
    """Variant 7: Fuses GeomAwareTrajectoryTCN (camera tracks+LOS) with Power-64, LiDAR-2D & Global Vision via GatedFusion."""

    def __init__(self, f_obj: int, f_frame: int, mod_dims: dict[str, int], d: int = 48, n_horizons: int = 3, dropout: float = 0.2):
        super().__init__()
        self.names = ["traj"] + list(mod_dims)
        self.traj_branch = GeomAwareTrajectoryTCN(f_obj, f_frame, d=d, n_horizons=n_horizons, dropout=dropout)
        self.proj = nn.ModuleDict({
            m: nn.Sequential(nn.Linear(dim, d), nn.LayerNorm(d), nn.GELU(), nn.Dropout(dropout))
            for m, dim in mod_dims.items()
        })
        self.mod_tcn = nn.ModuleDict({m: _ResCausalBlock(d, dilation=1, dropout=dropout) for m in mod_dims})
        self.fusion = GatedFusion(len(self.names), d)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(d, n_horizons))

    def forward(self, x_obj: torch.Tensor, x_frame: torch.Tensor, x_mods: dict[str, torch.Tensor], avail: torch.Tensor) -> torch.Tensor:
        # avail: (B, T, M_other) corresponding to mod_dims order
        traj_logits, traj_emb = self.traj_branch.encode_features(x_obj, x_frame)
        cam_ok = (avail[:, -1, 0] > 0.5) if "vision" in x_mods else ((x_obj[:, -1, :, 0].sum(dim=1) > 0.5))
        toks = [traj_emb]
        av_list = [cam_ok.to(traj_emb.dtype)]
        for j, m in enumerate(self.proj):
            hm = self.mod_tcn[m](self.proj[m](x_mods[m]))[:, -1]
            toks.append(hm)
            av_list.append(avail[:, -1, j].to(traj_emb.dtype))
        tok_stack = torch.stack(toks, dim=1)
        av_stack = torch.stack(av_list, dim=1)
        fused = self.fusion(tok_stack, av_stack)
        # Residual blend with explicit Noisy-OR trajectory logit when camera is present
        return self.head(fused) + 0.35 * cam_ok.to(fused.dtype).unsqueeze(-1) * traj_logits
