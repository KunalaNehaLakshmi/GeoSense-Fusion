from __future__ import annotations
import time
import torch
from torch import nn
from .fusion import FUSIONS
from .temporal import HEADS


class FusionTemporalModel(nn.Module):
    """per-modality projector -> per-time-step fusion (masked by availability) -> temporal head -> multi-horizon logits.

    forward(x, avail): x = {name: (B,T,D_name)}, avail = (B,T,M) in {0,1} ordered like `modality_dims`."""
    def __init__(self, modality_dims: dict, fusion="transformer", head="ssm", d=48, n_horizons=3, **head_kw):
        super().__init__()
        self.names = list(modality_dims); self.fusion_name, self.head_name = fusion, head
        self.proj = nn.ModuleDict({n: nn.Sequential(nn.Linear(dim, d), nn.GELU(), nn.LayerNorm(d)) for n, dim in modality_dims.items()})
        self.fusion = FUSIONS[fusion](len(self.names), d); self.head = HEADS[head](d, n_horizons, **head_kw)

    def forward(self, x, avail):
        B, T, M = avail.shape
        tokens = torch.stack([self.proj[n](x[n] * avail[..., i:i + 1]) for i, n in enumerate(self.names)], dim=2)   # (B,T,M,d)
        fused = self.fusion(tokens.reshape(B * T, M, -1), avail.reshape(B * T, M)).reshape(B, T, -1)
        return self.head(fused)


def count_parameters(model): return sum(p.numel() for p in model.parameters() if p.requires_grad)


@torch.no_grad()
def inference_latency_ms(model, x, avail, repeats=20):
    model.eval(); model(x, avail); t0 = time.perf_counter()
    for _ in range(repeats): model(x, avail)
    return 1000 * (time.perf_counter() - t0) / repeats
