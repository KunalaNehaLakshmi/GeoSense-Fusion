"""Multi-modal fusion layers. Input per time step: tokens (B, M, d) and availability (B, M) in {0,1}.

Preserves ConcatFusion, GatedFusion (fp16-safe), and MaskedTransformerFusion while adding:
* CrossAttentionFusion  - bidirectional cross-modal attention with availability masking
* UncertaintyMoEFusion  - reliability/uncertainty-weighted Mixture-of-Experts gating
* LateFusion            - modality-specific prediction-level evidence aggregation
"""
from __future__ import annotations
import torch
from torch import nn


class ConcatFusion(nn.Module):
    def __init__(self, n_modalities, d):
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(n_modalities * d + n_modalities, d), nn.GELU(), nn.LayerNorm(d))

    def forward(self, tokens, avail):
        B, M, d = tokens.shape
        return self.proj(torch.cat([(tokens * avail.unsqueeze(-1)).reshape(B, M * d), avail], dim=-1))


class GatedFusion(nn.Module):
    def __init__(self, n_modalities, d):
        super().__init__()
        self.score = nn.Linear(d, 1)
        self.out = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.LayerNorm(d))

    def forward(self, tokens, avail):
        s = self.score(tokens).squeeze(-1).float().masked_fill(avail < 0.5, -1e9)
        w = torch.softmax(s, dim=1) * (avail.sum(1, keepdim=True) > 0)       # all-missing -> zero vector
        return self.out((w.unsqueeze(-1).to(tokens.dtype) * tokens).sum(1))


class MaskedTransformerFusion(nn.Module):
    def __init__(self, n_modalities, d, heads=4, layers=2, dropout=0.1):
        super().__init__()
        self.mod_embed = nn.Parameter(torch.randn(n_modalities, d) * 0.02)
        self.cls = nn.Parameter(torch.zeros(1, 1, d))
        layer = nn.TransformerEncoderLayer(d, heads, dim_feedforward=2 * d, dropout=dropout, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)

    def forward(self, tokens, avail):
        B, M, d = tokens.shape
        x = torch.cat([self.cls.expand(B, -1, -1), tokens + self.mod_embed], dim=1)
        pad = torch.cat([torch.zeros(B, 1, dtype=torch.bool, device=tokens.device), avail < 0.5], dim=1)   # True = ignore
        return self.norm(self.enc(x, src_key_padding_mask=pad)[:, 0])


class CrossAttentionFusion(nn.Module):
    """Learned summary query attends over valid modality embeddings via MultiheadAttention + FFN."""

    def __init__(self, n_modalities, d, heads=4, dropout=0.1):
        super().__init__()
        self.mod_embed = nn.Parameter(torch.randn(n_modalities, d) * 0.02)
        self.query = nn.Parameter(torch.randn(1, 1, d) * 0.02)
        self.cross = nn.MultiheadAttention(d, heads, dropout=dropout, batch_first=True)
        self.self_attn = nn.MultiheadAttention(d, heads, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(d)
        self.norm2 = nn.LayerNorm(d)
        self.ffn = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Dropout(dropout), nn.Linear(2 * d, d))
        self.norm3 = nn.LayerNorm(d)

    def forward(self, tokens, avail):
        B, M, d = tokens.shape
        kv = tokens + self.mod_embed
        kpad = avail < 0.5
        all_missing = kpad.all(dim=1)
        # Prevent all-masked NaN inside MultiheadAttention by temporarily unmasking slot 0 if all missing
        safe_kpad = kpad.clone()
        if all_missing.any():
            safe_kpad[all_missing, 0] = False
        kv_sa, _ = self.self_attn(kv, kv, kv, key_padding_mask=safe_kpad, need_weights=False)
        kv = self.norm1(kv + kv_sa)
        q = self.query.expand(B, -1, -1)
        attn_out, _ = self.cross(q, kv, kv, key_padding_mask=safe_kpad, need_weights=False)
        h = self.norm2(q.squeeze(1) + attn_out.squeeze(1))
        h = self.norm3(h + self.ffn(h))
        return h * (~all_missing).unsqueeze(-1).to(h.dtype)


class UncertaintyMoEFusion(nn.Module):
    """Reliability & uncertainty-weighted Mixture-of-Experts fusion.

    Predicts per-modality log-variance / uncertainty sigma^2 and expert weights, combining
    inverse-variance precision weighting with availability masking and dynamic expert gating.
    """

    def __init__(self, n_modalities, d, dropout=0.1):
        super().__init__()
        self.mod_embed = nn.Parameter(torch.randn(n_modalities, d) * 0.02)
        self.experts = nn.ModuleList([
            nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Dropout(dropout), nn.Linear(d, d))
            for _ in range(n_modalities)
        ])
        self.log_var = nn.Linear(d, 1)
        self.gate = nn.Sequential(nn.Linear(d + 1, d // 2), nn.GELU(), nn.Linear(d // 2, 1))
        self.out = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.LayerNorm(d))

    def forward(self, tokens, avail):
        B, M, d = tokens.shape
        tok_e = tokens + self.mod_embed
        exp_outs = torch.stack([self.experts[i](tok_e[:, i, :]) for i in range(M)], dim=1)  # (B, M, d)
        lv = torch.clamp(self.log_var(tok_e), -6.0, 6.0)
        prec = torch.exp(-lv)  # higher precision = lower predicted uncertainty
        g_in = torch.cat([tok_e, lv], dim=-1)
        logits = self.gate(g_in).squeeze(-1).float() + torch.log(prec.squeeze(-1).float() + 1e-6)
        logits = logits.masked_fill(avail < 0.5, -1e9)
        w = torch.softmax(logits, dim=1) * (avail.sum(1, keepdim=True) > 0)
        fused = (w.unsqueeze(-1).to(exp_outs.dtype) * exp_outs).sum(dim=1)
        return self.out(fused)


class LateFusion(nn.Module):
    """Prediction-level late fusion operating cleanly inside the (B, M, d) token interface."""

    def __init__(self, n_modalities, d):
        super().__init__()
        self.mod_heads = nn.ModuleList([nn.Sequential(nn.Linear(d, d), nn.Tanh()) for _ in range(n_modalities)])
        self.mod_weights = nn.Parameter(torch.zeros(n_modalities))
        self.norm = nn.LayerNorm(d)

    def forward(self, tokens, avail):
        B, M, d = tokens.shape
        ev = torch.stack([self.mod_heads[i](tokens[:, i, :]) for i in range(M)], dim=1)
        w_log = self.mod_weights.unsqueeze(0).expand(B, -1).float().masked_fill(avail < 0.5, -1e9)
        w = torch.softmax(w_log, dim=1) * (avail.sum(1, keepdim=True) > 0)
        return self.norm((w.unsqueeze(-1).to(ev.dtype) * ev).sum(dim=1))


FUSIONS = {
    "concat": ConcatFusion,
    "gated": GatedFusion,
    "transformer": MaskedTransformerFusion,
    "cross_attn": CrossAttentionFusion,
    "moe": UncertaintyMoEFusion,
    "late": LateFusion,
}
