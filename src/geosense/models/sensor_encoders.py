"""Dedicated 2D/3D LiDAR and Radar spatial + temporal neural architectures (Phases 4 & 5).

Preserves existing `LiDARPointEncoder` and `RadarEncoder` while adding:
- 3D LiDAR: PointNetPlusPlusEncoder, DGCNNEncoder, VoxelBEVCNNEncoder, PointTransformerEncoder
- 2D LiDAR: PolarCNN2DLidar, BEVRangeCNN2DLidar, PointNet2DLidar
- Radar:    Radar2DCNNEncoder, RadarPointNetEncoder, RadarTransformerEncoder
- Sequence: SensorTemporalPredictor (pairs any frame encoder with GRU/LSTM/TCN/Transformer)
"""
from __future__ import annotations
import torch
import torch.nn.functional as F
from torch import nn
from .temporal import HEADS


class LiDARPointEncoder(nn.Module):
    """Point-wise MLP + masked max pooling. Input BxNxC; padding mask optional (True=valid)."""

    def __init__(self, in_channels=4, hidden=64, out=128):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(in_channels, hidden), nn.ReLU(), nn.Linear(hidden, out), nn.ReLU())

    def forward(self, x, mask=None):
        z = self.mlp(x)
        if mask is not None:
            z = z.masked_fill(~mask.bool().unsqueeze(-1), -1e4)
        return z.max(dim=1).values


class RadarEncoder(nn.Module):
    """Radar feature encoder. Input BxTxF (range-Doppler-derived or tabular radar features)."""

    def __init__(self, in_features, hidden=64, out=128):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_features, hidden), nn.GELU(), nn.Linear(hidden, out), nn.GELU())

    def forward(self, x):
        return self.net(x.mean(dim=1) if x.ndim == 3 else x)


def _fps_indices(xyz: torch.Tensor, n_sample: int) -> torch.Tensor:
    """Farthest Point Sampling on xyz (B, N, 3) -> (B, n_sample) indices."""
    B, N, _ = xyz.shape
    device = xyz.device
    n_sample = min(n_sample, N)
    centroids = torch.zeros(B, n_sample, dtype=torch.long, device=device)
    distance = torch.full((B, N), 1e10, device=device)
    farthest = torch.zeros(B, dtype=torch.long, device=device)
    batch_idx = torch.arange(B, dtype=torch.long, device=device)
    for i in range(n_sample):
        centroids[:, i] = farthest
        c = xyz[batch_idx, farthest, :].unsqueeze(1)
        dist = torch.sum((xyz - c) ** 2, dim=-1)
        distance = torch.minimum(distance, dist)
        farthest = torch.argmax(distance, dim=-1)
    return centroids


class PointNetPlusPlusEncoder(nn.Module):
    """Hierarchical PointNet++ encoder using FPS + kNN local Set Abstraction + global pooling."""

    def __init__(self, in_channels=4, out=128, n_centers=64, k_neighbors=16):
        super().__init__()
        self.n_centers = n_centers
        self.k_neighbors = k_neighbors
        self.sa1 = nn.Sequential(
            nn.Linear(in_channels + 3, 64), nn.GELU(), nn.LayerNorm(64),
            nn.Linear(64, 96), nn.GELU(),
        )
        self.sa2 = nn.Sequential(nn.Linear(96 + 3, 128), nn.GELU(), nn.Linear(128, out), nn.LayerNorm(out))

    def forward(self, x, mask=None):
        B, N, C = x.shape
        xyz = x[:, :, :3]
        idx_c = _fps_indices(xyz, self.n_centers)  # (B, M)
        M = idx_c.shape[1]
        c_xyz = torch.gather(xyz, 1, idx_c.unsqueeze(-1).expand(-1, -1, 3))  # (B, M, 3)
        dist = torch.cdist(c_xyz, xyz)  # (B, M, N)
        if mask is not None:
            dist = dist.masked_fill(~mask.bool().unsqueeze(1), 1e6)
        k = min(self.k_neighbors, N)
        _, knn_idx = torch.topk(dist, k=k, dim=-1, largest=False)  # (B, M, k)
        grouped = torch.gather(
            x.unsqueeze(1).expand(-1, M, -1, -1),
            2,
            knn_idx.unsqueeze(-1).expand(-1, -1, -1, C),
        )  # (B, M, k, C)
        rel_xyz = grouped[..., :3] - c_xyz.unsqueeze(2)
        feat = self.sa1(torch.cat([rel_xyz, grouped], dim=-1)).max(dim=2).values  # (B, M, 96)
        g_feat = self.sa2(torch.cat([c_xyz, feat], dim=-1)).max(dim=1).values  # (B, out)
        return g_feat


class DGCNNEncoder(nn.Module):
    """Dynamic Graph CNN (EdgeConv) over 3D point clouds."""

    def __init__(self, in_channels=4, out=128, k=12, subsample=128):
        super().__init__()
        self.k = k
        self.subsample = subsample
        self.ec1 = nn.Sequential(nn.Linear(2 * in_channels, 64), nn.LeakyReLU(0.2), nn.LayerNorm(64))
        self.ec2 = nn.Sequential(nn.Linear(2 * 64, 96), nn.LeakyReLU(0.2), nn.LayerNorm(96))
        self.proj = nn.Sequential(nn.Linear(64 + 96, out), nn.GELU(), nn.LayerNorm(out))

    def _edge_conv(self, f: torch.Tensor, mlp: nn.Module) -> torch.Tensor:
        B, N, C = f.shape
        dist = torch.cdist(f[:, :, :3] if C >= 3 else f, f[:, :, :3] if C >= 3 else f)
        k = min(self.k, N)
        _, idx = torch.topk(dist, k=k, dim=-1, largest=False)
        neigh = torch.gather(f.unsqueeze(1).expand(-1, N, -1, -1), 2, idx.unsqueeze(-1).expand(-1, -1, -1, C))
        center = f.unsqueeze(2).expand(-1, -1, k, -1)
        edge = torch.cat([center, neigh - center], dim=-1)
        return mlp(edge).max(dim=2).values

    def forward(self, x, mask=None):
        if x.shape[1] > self.subsample:
            step = max(x.shape[1] // self.subsample, 1)
            x = x[:, ::step, :][:, : self.subsample, :]
        h1 = self._edge_conv(x, self.ec1)
        h2 = self._edge_conv(h1, self.ec2)
        h = torch.cat([h1, h2], dim=-1)
        return self.proj(h).max(dim=1).values


class PointTransformerEncoder(nn.Module):
    """Self-attention point-cloud encoder over FPS-subsampled 3D points."""

    def __init__(self, in_channels=4, out=128, n_pts=96, heads=4):
        super().__init__()
        self.n_pts = n_pts
        self.embed = nn.Sequential(nn.Linear(in_channels, out), nn.GELU(), nn.LayerNorm(out))
        self.pos = nn.Sequential(nn.Linear(3, out), nn.GELU())
        layer = nn.TransformerEncoderLayer(out, heads, dim_feedforward=2 * out, dropout=0.1, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(out)

    def forward(self, x, mask=None):
        idx = _fps_indices(x[:, :, :3], self.n_pts)
        sub = torch.gather(x, 1, idx.unsqueeze(-1).expand(-1, -1, x.shape[-1]))
        h = self.embed(sub) + self.pos(sub[:, :, :3])
        h = self.norm(self.enc(h))
        return h.mean(dim=1)


class VoxelBEVCNNEncoder(nn.Module):
    """2D/BEV CNN over 4-channel voxelized 3D LiDAR pillars (B, 4, H, W)."""

    def __init__(self, in_channels=4, out=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, 32, 3, padding=1), nn.BatchNorm2d(32), nn.GELU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.GELU(), nn.MaxPool2d(2),
            nn.Conv2d(64, out, 3, padding=1), nn.BatchNorm2d(out), nn.GELU(),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
        )

    def forward(self, x):
        return self.net(x)


class PolarCNN2DLidar(nn.Module):
    """Circular-padded 1D CNN over 2D LiDAR polar profiles (B, 2, 32)."""

    def __init__(self, in_channels=2, out=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(in_channels, 32, kernel_size=5, padding=2, padding_mode="circular"), nn.GELU(),
            nn.Conv1d(32, 64, kernel_size=3, padding=1, padding_mode="circular"), nn.GELU(),
            nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Linear(64, out), nn.LayerNorm(out),
        )

    def forward(self, x):
        return self.net(x)


class BEVRangeCNN2DLidar(nn.Module):
    """2D CNN over 2D LiDAR Cartesian occupancy grid (B, 2, 32, 32)."""

    def __init__(self, in_channels=2, out=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, 24, 3, padding=1), nn.GELU(), nn.MaxPool2d(2),
            nn.Conv2d(24, 48, 3, padding=1), nn.GELU(), nn.MaxPool2d(2),
            nn.Conv2d(48, out, 3, padding=1), nn.GELU(),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
        )

    def forward(self, x):
        return self.net(x)


class PointNet2DLidar(nn.Module):
    """Point-based encoder for 2D LiDAR (B, N, 4) -> (B, out)."""

    def __init__(self, in_channels=4, out=64):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(in_channels, 48), nn.GELU(), nn.Linear(48, out), nn.GELU())

    def forward(self, x):
        mask = (x.abs().sum(dim=-1) > 1e-6)
        z = self.mlp(x)
        z = z.masked_fill(~mask.unsqueeze(-1), -1e4)
        return z.max(dim=1).values * (mask.any(dim=1, keepdim=True).to(z.dtype))


class Radar2DCNNEncoder(nn.Module):
    """2D CNN on log-Range-Doppler + CFAR SNR maps (B, 2, 64, 64)."""

    def __init__(self, in_channels=2, out=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, 32, 3, padding=1), nn.BatchNorm2d(32), nn.GELU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.GELU(), nn.MaxPool2d(2),
            nn.Conv2d(64, out, 3, padding=1), nn.BatchNorm2d(out), nn.GELU(),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
        )

    def forward(self, x):
        return self.net(x)


class RadarTransformerEncoder(nn.Module):
    """Spatial patch Transformer over Range-Doppler maps (B, 2, 64, 64)."""

    def __init__(self, in_channels=2, out=128, patch=8, heads=4):
        super().__init__()
        self.patch_emb = nn.Conv2d(in_channels, out, kernel_size=patch, stride=patch)
        n_tok = (64 // patch) ** 2
        self.pos = nn.Parameter(torch.randn(1, n_tok, out) * 0.02)
        layer = nn.TransformerEncoderLayer(out, heads, dim_feedforward=2 * out, dropout=0.1, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(out)

    def forward(self, x):
        z = self.patch_emb(x).flatten(2).transpose(1, 2) + self.pos
        return self.norm(self.enc(z)).mean(dim=1)


class SensorTemporalPredictor(nn.Module):
    """Applies a spatial frame encoder across (B, T, ...) followed by a temporal head -> (B, n_out)."""

    def __init__(self, frame_encoder: nn.Module, embed_dim: int, n_out: int, head_name: str = "gru"):
        super().__init__()
        self.encoder = frame_encoder
        self.head = HEADS[head_name](embed_dim, n_out)

    def forward(self, x_seq):
        B, T = x_seq.shape[:2]
        flat = x_seq.reshape(B * T, *x_seq.shape[2:])
        emb = self.encoder(flat).reshape(B, T, -1)
        return self.head(emb)
