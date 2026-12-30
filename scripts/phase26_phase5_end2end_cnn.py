"""Phase 26 Phase 5: End-to-End Image CNN Comparison (EfficientNet-B0 & ResNet-18 / MobileNetV3).

Compares on identical MM6 splits (`train=[17,25], val=[20,28], test=[21,24]`):
1. Whole-frame single-image CNN (`t`)
2. LOS-region cropped image CNN (`t`, cropped from `configs/link_annotations.yaml`)
3. Multi-frame LOS-region temporal CNN (`t-4, t-2, t` + causal difference frame `|I_t - I_{t-2}|`)
4. Engineered feature baseline (`1_frame_summary_gru` / `6_geom_aware_traj_tcn`)

Uses negative subsampling (1:4 pos:neg per episode) during training ONLY for tractability,
while evaluating on ALL Validation (`[20, 28]`) and ALL Test (`[21, 24]`) windows!
"""
from __future__ import annotations

import hashlib
import io
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tvm
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from geosense.checkpointing import atomic_write_bytes, atomic_write_json
from geosense.data.los_geometry import load_link_corridors
from geosense.data.real_dataset import discover_source
from geosense.data.real_features import REAL_HORIZON_COLS
from geosense.decision.handoff import HandoffConfig
from geosense.evaluation.blockage_metrics import (
    block_bootstrap_ci,
    classification_summary,
    event_level_handoff_summary,
    recall_at_fa_per_min,
    recall_by_lead_time,
    tune_threshold_val,
)
from geosense.experiments.ledger import append_ledger_row
from geosense.models.phase24_models import masked_bce_with_options

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data/processed/real_data"
SPLIT_V2 = ROOT / "data/splits/real_data/multimodal_6_scenarios_v2"
CROP_CACHE = ROOT / "results/real_data/phase26/vision_crop_cache"
OUT_DIR = ROOT / "results/real_data/phase26/phase5_cnn"
LEDGER = ROOT / "results/experiment_ledger.csv"

FRAME_H, FRAME_W = 96, 160


def _set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True


def _build_or_open_memmap(sid: int) -> np.memmap:
    """Cache resized RGB frames `(N, 96, 160, 3)` uint8 in ascending ZIP header_offset order."""
    CROP_CACHE.mkdir(parents=True, exist_ok=True)
    eps = pd.read_pickle(PROC / f"scenario{sid}_episodes.pkl")
    df = pd.concat([e.reset_index(drop=True) for e in eps], ignore_index=True)
    n = len(df)
    mm_path = CROP_CACHE / f"rgb_{sid}.npy"
    done_flag = CROP_CACHE / f"rgb_{sid}.done"
    if mm_path.exists() and done_flag.exists() and int(done_flag.read_text().strip()) == n:
        return np.lib.format.open_memmap(mm_path, mode="r", dtype=np.uint8, shape=(n, FRAME_H, FRAME_W, 3))

    mm = np.lib.format.open_memmap(mm_path, mode="w+", dtype=np.uint8, shape=(n, FRAME_H, FRAME_W, 3))
    rgb_paths = df["rgb_path"].tolist()
    t0 = time.perf_counter()

    def _dec_zip(raw: bytes | None):
        if not raw:
            return np.zeros((FRAME_H, FRAME_W, 3), dtype=np.uint8)
        im = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_REDUCED_COLOR_4)
        return cv2.resize(cv2.cvtColor(im, cv2.COLOR_BGR2RGB), (FRAME_W, FRAME_H)) if im is not None else np.zeros((FRAME_H, FRAME_W, 3), dtype=np.uint8)

    def _dec_file(p: Path | None):
        if p is None or not p.is_file():
            return np.zeros((FRAME_H, FRAME_W, 3), dtype=np.uint8)
        im = cv2.imread(str(p), cv2.IMREAD_REDUCED_COLOR_4)
        return cv2.resize(cv2.cvtColor(im, cv2.COLOR_BGR2RGB), (FRAME_W, FRAME_H)) if im is not None else np.zeros((FRAME_H, FRAME_W, 3), dtype=np.uint8)

    with discover_source(sid, extracted_base=ROOT / "data/extracted", raw_base=ROOT / "data/raw") as src, ThreadPoolExecutor(max_workers=8) as pool:
        if src.mode == "zip":
            items = []
            for ri, rp in enumerate(rgb_paths):
                key, _ = src.resolve_member(rp)
                if key is not None:
                    items.append((src._zf.getinfo(key).header_offset, ri, key))
            items.sort(key=lambda x: x[0])
        else:
            items = [(ri, ri, src.resolve_member(rp)[0]) for ri, rp in enumerate(rgb_paths)]

        for b0 in range(0, len(items), 256):
            ch = items[b0 : b0 + 256]
            ris = [it[1] for it in ch]
            ks = [it[2] for it in ch]
            if src.mode == "extracted":
                imgs = list(pool.map(_dec_file, [src.data_root / k if k else None for k in ks]))
            else:
                raws = [src.read_bytes(k) for k in ks]
                imgs = list(pool.map(_dec_zip, raws))
            mm[ris] = np.stack(imgs, axis=0)
    mm.flush()
    del mm
    done_flag.write_text(str(n), encoding="utf-8")
    print(f"[RGB Cache s{sid:02d}] saved {n}x({FRAME_H}x{FRAME_W}) in {time.perf_counter()-t0:.1f}s", flush=True)
    return np.lib.format.open_memmap(mm_path, mode="r", dtype=np.uint8, shape=(n, FRAME_H, FRAME_W, 3))


def _load_backbone(kind: str):
    if kind == "efficientnet_b0":
        m = tvm.efficientnet_b0(weights=tvm.EfficientNet_B0_Weights.IMAGENET1K_V1)
        feat_dim = m.classifier[1].in_features
        # Freeze early stem/blocks, fine-tune last 2 MBConv blocks + conv_head
        for p in m.features[:-2].parameters():
            p.requires_grad = False
        m.classifier = nn.Identity()
        return m, feat_dim, "efficientnet_b0_IMAGENET1K_V1"
    if kind == "resnet18":
        try:
            m = tvm.resnet18(weights=tvm.ResNet18_Weights.IMAGENET1K_V1)
            tag = "resnet18_IMAGENET1K_V1"
        except Exception:
            m = tvm.mobilenet_v3_large(weights=tvm.MobileNet_V3_Large_Weights.IMAGENET1K_V1)
            feat_dim = m.classifier[0].in_features
            for p in m.features[:-3].parameters():
                p.requires_grad = False
            m.classifier = nn.Identity()
            return m, feat_dim, "mobilenet_v3_large_IMAGENET1K_V1_fallback"
        feat_dim = m.fc.in_features
        for p in [m.conv1, m.bn1, m.layer1, m.layer2]:
            for prm in p.parameters():
                prm.requires_grad = False
        m.fc = nn.Identity()
        return m, feat_dim, tag
    raise ValueError(kind)


class End2EndVisionCNN(nn.Module):
    """Whole-frame, LOS-crop, or multi-frame + diff CNN predictor."""

    def __init__(self, backbone_kind: str = "efficientnet_b0", mode: str = "whole", dropout: float = 0.3):
        super().__init__()
        self.mode = mode
        self.backbone, feat_dim, self.backbone_tag = _load_backbone(backbone_kind)
        if mode == "multiframe_los":
            # Takes 3 frames [t-4, t-2, t] + diff |t - t-2| encoded cleanly by shared backbone -> GRU/proj
            self.diff_enc = nn.Sequential(
                nn.Conv2d(3, 16, 3, stride=2, padding=1), nn.ReLU(),
                nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.ReLU(),
                nn.AdaptiveAvgPool2d(1), nn.Flatten(),
            )
            self.seq_gru = nn.GRU(feat_dim, 64, batch_first=True)
            self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(64 + 32, 3))
        else:
            self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(feat_dim, 3))

    def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
        # whole/los_crop: (B, 3, H, W); multiframe_los: (B, 3, 3, H, W)
        mean = torch.tensor([0.485, 0.456, 0.406], device=x_seq.device, dtype=x_seq.dtype).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], device=x_seq.device, dtype=x_seq.dtype).view(1, 3, 1, 1)
        if self.mode == "multiframe_los":
            b, t, c, h, w = x_seq.shape
            xn = (x_seq.view(b * t, c, h, w) - mean) / std
            embs = self.backbone(xn).view(b, t, -1)
            h_gru, _ = self.seq_gru(embs)
            diff = torch.abs(x_seq[:, -1] - x_seq[:, 1])
            d_emb = self.diff_enc(diff)
            return self.head(torch.cat([h_gru[:, -1], d_emb], dim=-1))
        xn = (x_seq - mean) / std
        return self.head(self.backbone(xn))


def _prepare_split_indices(split_name: str, mmaps: dict[int, np.memmap], corridors: dict, subsample_neg_ratio: int | None = None, seed: int = 0):
    eps = pd.read_pickle(SPLIT_V2 / f"{split_name}_episodes.pkl")
    scen_offsets = {}
    for sid in (17, 20, 21, 24, 25, 28):
        off = 0
        for e_i, e in enumerate(pd.read_pickle(PROC / f"scenario{sid}_episodes.pkl")):
            scen_offsets[(sid, e_i)] = off
            off += len(e)

    rng = np.random.default_rng(seed)
    rows = []
    ep_meta = []
    for ep in eps:
        sid = int(ep["scenario_id"].iloc[0])
        ei = int(ep["episode_num"].iloc[0]) if "episode_num" in ep else int(ep["seq"].iloc[0] % 1000)
        off0 = scen_offsets[(sid, ei)]
        y = ep[list(REAL_HORIZON_COLS)].to_numpy(np.float32)
        blk = ep["blocked"].to_numpy()
        corr = corridors[sid]
        # Pixel crop box around annotated corridor
        cx0 = max(0, int((corr.x_min - 0.05) * FRAME_W))
        cx1 = min(FRAME_W, max(cx0 + 32, int((corr.x_max + 0.05) * FRAME_W)))
        cy0 = max(0, int((corr.y_min - 0.05) * FRAME_H))
        cy1 = min(FRAME_H, max(cy0 + 32, int((corr.y_max + 0.05) * FRAME_H)))
        # Keep index >= 4 so t-4 is valid strictly inside same episode
        valid = np.flatnonzero((np.arange(len(ep)) >= 4) & (blk == 0) & ~np.isnan(y).all(axis=1))
        if subsample_neg_ratio is not None:
            pos_idx = valid[np.nanmax(y[valid], axis=1) == 1.0]
            neg_idx = valid[np.nanmax(y[valid], axis=1) == 0.0]
            keep_n = min(len(neg_idx), subsample_neg_ratio * max(len(pos_idx), 1))
            neg_pick = rng.choice(neg_idx, size=keep_n, replace=False) if keep_n > 0 else np.empty(0, int)
            valid = np.sort(np.concatenate([pos_idx, neg_pick]))
        for li in valid:
            rows.append((sid, off0 + int(li), cx0, cy0, cx1, cy1, int(ep["seq"].iloc[0]), int(li)))
        ep_meta.append({
            "seq": int(ep["seq"].iloc[0]), "sid": sid, "len": len(ep),
            "t_sec": ep["t_sec"].to_numpy(np.float64), "blocked": (blk == 1),
        })

    sids_arr = np.array([r[0] for r in rows], dtype=np.int32)
    gidx_arr = np.array([r[1] for r in rows], dtype=np.int64)
    crop_arr = np.array([r[2:6] for r in rows], dtype=np.int32)
    seq_arr = np.array([r[6] for r in rows], dtype=np.int32)
    lidx_arr = np.array([r[7] for r in rows], dtype=np.int32)

    # Gather labels matching rows
    ep_by_seq = {int(ep["seq"].iloc[0]): ep[list(REAL_HORIZON_COLS)].to_numpy(np.float32) for ep in eps}
    y_arr = np.stack([ep_by_seq[sq][li] for sq, li in zip(seq_arr, lidx_arr)], axis=0)
    return {"sid": sids_arr, "gidx": gidx_arr, "crop": crop_arr, "seq": seq_arr, "lidx": lidx_arr, "y": y_arr, "ep_meta": ep_meta}


def _fetch_cnn_batch(split_d: dict, idx: np.ndarray, mmaps: dict, mode: str, device: str, augment: bool = False, rng=None) -> torch.Tensor:
    b = len(idx)
    if mode == "whole":
        arr = np.empty((b, FRAME_H, FRAME_W, 3), dtype=np.uint8)
        for j, ri in enumerate(idx):
            arr[j] = mmaps[int(split_d["sid"][ri])][int(split_d["gidx"][ri])]
        if augment and rng is not None:
            if rng.random() < 0.5:
                arr = np.ascontiguousarray(arr[:, :, ::-1, :])
        return torch.as_tensor(arr, dtype=torch.float32, device=device).permute(0, 3, 1, 2) / 255.0

    tgt_sz = 96
    if mode == "los_crop":
        arr = np.empty((b, tgt_sz, tgt_sz, 3), dtype=np.uint8)
        for j, ri in enumerate(idx):
            x0, y0, x1, y1 = split_d["crop"][ri]
            crop = mmaps[int(split_d["sid"][ri])][int(split_d["gidx"][ri]), y0:y1, x0:x1]
            arr[j] = cv2.resize(crop, (tgt_sz, tgt_sz))
        if augment and rng is not None and rng.random() < 0.5:
            arr = np.ascontiguousarray(arr[:, :, ::-1, :])
        return torch.as_tensor(arr, dtype=torch.float32, device=device).permute(0, 3, 1, 2) / 255.0

    # multiframe_los: [t-4, t-2, t]
    arr = np.empty((b, 3, tgt_sz, tgt_sz, 3), dtype=np.uint8)
    for j, ri in enumerate(idx):
        sid = int(split_d["sid"][ri])
        gi = int(split_d["gidx"][ri])
        x0, y0, x1, y1 = split_d["crop"][ri]
        mm = mmaps[sid]
        for tk, off in enumerate((-4, -2, 0)):
            arr[j, tk] = cv2.resize(mm[gi + off, y0:y1, x0:x1], (tgt_sz, tgt_sz))
    if augment and rng is not None and rng.random() < 0.5:
        arr = np.ascontiguousarray(arr[:, :, :, ::-1, :])
    return torch.as_tensor(arr, dtype=torch.float32, device=device).permute(0, 1, 4, 2, 3) / 255.0


def _train_eval_cnn(name: str, backbone: str, mode: str, tr_d, va_d, te_d, mmaps: dict, epochs: int = 8, seed: int = 0, device: str = "cuda") -> dict:
    t0 = time.perf_counter()
    _set_seed(seed)
    mdl = End2EndVisionCNN(backbone, mode).to(device)
    ckpt_p = OUT_DIR / f"{name}_s{seed}.pt"

    def _pred_all(sd_d, stride: int = 1):
        mdl.eval(); zs = []
        bs = 128 if mode != "multiframe_los" else 64
        idxs = np.arange(0, len(sd_d["y"]), stride)
        with torch.no_grad():
            for i in range(0, len(idxs), bs):
                xb = _fetch_cnn_batch(sd_d, idxs[i : i + bs], mmaps, mode, device)
                with torch.autocast(device_type="cuda" if device == "cuda" else "cpu", dtype=torch.float16, enabled=(device == "cuda")):
                    zs.append(mdl(xb).float().cpu().numpy())
        return np.concatenate(zs, axis=0)

    if ckpt_p.exists():
        ck = torch.load(ckpt_p, map_location=device, weights_only=False)
        mdl.load_state_dict(ck["best_model"])
        zv = _pred_all(va_d, stride=1)
        cal = ck["calibration"]
        def _pl(z): return 1.0 / (1.0 + np.exp(-np.clip(z * np.asarray(cal["a"]) + np.asarray(cal["b"]), -40.0, 40.0)))
        pv_cal = _pl(zv)
        thrs = ck["val_thrs"]
        pt_cal = _pl(_pred_all(te_d, stride=1))
        val_met = {hc: classification_summary(va_d["y"][:, h], pv_cal[:, h], thrs[h]) for h, hc in enumerate(REAL_HORIZON_COLS)}
        te_met = {hc: classification_summary(te_d["y"][:, h], pt_cal[:, h], thrs[h]) for h, hc in enumerate(REAL_HORIZON_COLS)}
    else:
        y_tr = tr_d["y"]
        pw = [float(np.clip(((~np.isnan(y_tr[:, h])).sum() - max(float(y_tr[~np.isnan(y_tr[:, h]), h].sum()), 1.0)) / max(float(y_tr[~np.isnan(y_tr[:, h]), h].sum()), 1.0), 1.0, 20.0)) for h in range(3)]
        pos_w = torch.tensor(pw, dtype=torch.float32, device=device)
        opt = torch.optim.AdamW([p for p in mdl.parameters() if p.requires_grad], lr=4e-4, weight_decay=2e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
        scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda"))
        rng = np.random.default_rng(seed)

        best_ap, best_st, bad = -1.0, None, 0
        bs_tr = 64 if mode != "multiframe_los" else 32
        va_sub_y = va_d["y"][::4]
        for ep_i in range(epochs):
            mdl.train()
            perm = rng.permutation(len(y_tr))
            for i in range(0, len(y_tr), bs_tr):
                idx = perm[i : i + bs_tr]
                xb = _fetch_cnn_batch(tr_d, idx, mmaps, mode, device, augment=True, rng=rng)
                yb = torch.as_tensor(y_tr[idx], dtype=torch.float32, device=device)
                opt.zero_grad(set_to_none=True)
                with torch.autocast(device_type="cuda" if device == "cuda" else "cpu", dtype=torch.float16, enabled=(device == "cuda")):
                    loss = masked_bce_with_options(mdl(xb), yb, pos_w)
                scaler.scale(loss).backward(); scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0)
                scaler.step(opt); scaler.update()
            sched.step()
            zv_sub = _pred_all(va_d, stride=4)
            pv_sub = 1.0 / (1.0 + np.exp(-np.clip(zv_sub, -40.0, 40.0)))
            from sklearn.metrics import average_precision_score
            vap = float(np.mean([average_precision_score(va_sub_y[~np.isnan(va_sub_y[:, h]), h].astype(int), pv_sub[~np.isnan(va_sub_y[:, h]), h]) for h in range(3)]))
            if vap > best_ap:
                best_ap = vap; best_st = {k: v.detach().cpu().clone() for k, v in mdl.state_dict().items()}; bad = 0
            else:
                bad += 1
                if bad >= 3:
                    break

        if best_st:
            mdl.load_state_dict(best_st)
        zv = _pred_all(va_d, stride=1)
        a, b = [], []
        for h in range(3):
            mv = ~np.isnan(va_d["y"][:, h])
            lr_c = LogisticRegression(C=1e4).fit(zv[mv, h : h + 1], va_d["y"][mv, h].astype(int))
            a.append(float(lr_c.coef_[0, 0])); b.append(float(lr_c.intercept_[0]))
        cal = {"a": a, "b": b}
        def _pl(z): return 1.0 / (1.0 + np.exp(-np.clip(z * np.asarray(cal["a"]) + np.asarray(cal["b"]), -40.0, 40.0)))

        pv_cal = _pl(zv)
        thrs = [tune_threshold_val(va_d["y"][:, h], pv_cal[:, h]) for h in range(3)]
        pt_cal = _pl(_pred_all(te_d, stride=1))
        val_met = {hc: classification_summary(va_d["y"][:, h], pv_cal[:, h], thrs[h]) for h, hc in enumerate(REAL_HORIZON_COLS)}
        te_met = {hc: classification_summary(te_d["y"][:, h], pt_cal[:, h], thrs[h]) for h, hc in enumerate(REAL_HORIZON_COLS)}
        buf = io.BytesIO(); torch.save({"best_model": best_st, "calibration": cal, "val_thrs": thrs}, buf)
        atomic_write_bytes(buf.getvalue(), ckpt_p)

    # Lead-time & FA evaluation on full Test windows
    ho_va, ho_te, lt_te = [], [], []
    for sd_d, p_arr, ho_out, lt_out in ((va_d, pv_cal, ho_va, None), (te_d, pt_cal, ho_te, lt_te)):
        for emeta in sd_d["ep_meta"]:
            m = sd_d["seq"] == emeta["seq"]
            rk = np.zeros(emeta["len"], dtype=np.float64)
            ev = np.zeros(emeta["len"], dtype=bool)
            li = sd_d["lidx"][m]
            rk[li] = p_arr[m].max(axis=1); rk[emeta["blocked"]] = 0.0; ev[li] = True
            ho_out.append((emeta["t_sec"], rk, emeta["blocked"]))
            if lt_out is not None:
                lt_out.append((emeta["t_sec"], emeta["blocked"], rk, ev))

    best_red, thr_ho = -1e9, 0.5
    for tc in np.arange(0.20, 0.90, 0.05):
        red = event_level_handoff_summary(ho_va, HandoffConfig(risk_threshold=float(tc)))["outage_reduction_pct"]
        if red > best_red: best_red, thr_ho = red, float(tc)

    fa_res = recall_at_fa_per_min(te_d["y"][:, 1], pt_cal[:, 1], ho_te, targets_fa_per_min=(2.0, 6.0), thr_grid=np.round(np.linspace(0.10, 0.96, 18), 3))
    lt_3b = recall_by_lead_time(lt_te, threshold=thr_ho, buckets=((0.0, 0.5), (0.5, 1.0), (1.0, 2.0)))
    ci_y1 = block_bootstrap_ci(te_d["y"][:, 1], pt_cal[:, 1], episode_ids=te_d["seq"], n_blocks=20, n_boot=300, seed=42)

    backbone_tag = mdl.backbone_tag
    del mdl
    if device == "cuda":
        torch.cuda.empty_cache()

    rec = {
        "name": name, "backbone": backbone_tag, "mode": mode, "seed": seed,
        "val_y1_pr": val_met["y_1"]["pr_auc"], "val_mean_pr": round(float(np.mean([val_met[hc]["pr_auc"] for hc in REAL_HORIZON_COLS])), 4),
        "val_metrics": val_met, "test_metrics": te_met, "test_y1_ci95": ci_y1,
        "recall_at_fa": fa_res, "lead_time_3b": lt_3b,
        "ckpt": str(ckpt_p.relative_to(ROOT)).replace("\\", "/"),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    append_ledger_row(
        LEDGER, f"p26_p5_{name}_s{seed}", {"backbone": backbone_tag, "mode": mode}, seed, "mm6_v2",
        {"val_y1_pr": rec["val_y1_pr"], "test_y05_pr": te_met["y_0.5"]["pr_auc"], "test_y1_pr": te_met["y_1"]["pr_auc"], "test_y2_pr": te_met["y_2"]["pr_auc"]},
        notes=f"Phase 26 Phase 5 End2End Vision ({backbone_tag}, {mode})", repo_root=ROOT,
    )
    return rec


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    corridors = load_link_corridors(ROOT / "configs/link_annotations.yaml")
    mmaps = {sid: _build_or_open_memmap(sid) for sid in (21, 24, 17, 20, 25, 28)}

    # Train uses 1:4 positive:negative subsampling; Val & Test evaluate on ALL windows!
    tr_d = _prepare_split_indices("train", mmaps, corridors, subsample_neg_ratio=4, seed=42)
    va_d = _prepare_split_indices("val", mmaps, corridors, subsample_neg_ratio=None, seed=42)
    te_d = _prepare_split_indices("test", mmaps, corridors, subsample_neg_ratio=None, seed=42)
    print(f"CNN Splits: Train(sub 1:4)={len(tr_d['y'])} | Val(ALL)={len(va_d['y'])} | Test(ALL)={len(te_d['y'])}", flush=True)

    runs = []
    for name, bk, md in (
        ("effnet_b0_whole", "efficientnet_b0", "whole"),
        ("effnet_b0_los_crop", "efficientnet_b0", "los_crop"),
        ("effnet_b0_multiframe_los", "efficientnet_b0", "multiframe_los"),
        ("resnet18_or_mnv3_los_crop", "resnet18", "los_crop"),
    ):
        r = _train_eval_cnn(name, bk, md, tr_d, va_d, te_d, mmaps, epochs=8, seed=0, device=device)
        runs.append(r)
        lt = r["lead_time_3b"]
        print(f"  [{name:26s}] ({r['backbone']}) Val y1={r['val_y1_pr']:.4f} | Test y05={r['test_metrics']['y_0.5']['pr_auc']:.4f} "
              f"y1={r['test_metrics']['y_1']['pr_auc']:.4f} y2={r['test_metrics']['y_2']['pr_auc']:.4f} | "
              f"LT={lt['<0.5s']['frame_recall']}/{lt['0.5-1s']['frame_recall']}/{lt['1-2s']['frame_recall']} [{r['elapsed_s']}s]", flush=True)

    # 3-seed confirmation on Val Winner
    winner = max(runs, key=lambda r: (r["val_mean_pr"], r["val_y1_pr"]))
    w_runs = [winner]
    bk_w = "efficientnet_b0" if "effnet" in winner["name"] else "resnet18"
    for sd in (1, 2):
        w_runs.append(_train_eval_cnn(winner["name"], bk_w, winner["mode"], tr_d, va_d, te_d, mmaps, epochs=8, seed=sd, device=device))

    atomic_write_json({"seed0_runs": runs, "winner_name": winner["name"], "winner_3seed_runs": w_runs}, OUT_DIR / "phase5_cnn_results.json")
    print(f"Saved {OUT_DIR / 'phase5_cnn_results.json'}")


if __name__ == "__main__":
    main()
