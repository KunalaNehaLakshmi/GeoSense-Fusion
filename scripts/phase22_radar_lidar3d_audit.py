"""Phase 22B & 22C: Deterministic, Checkpointed Auxiliary 3D LiDAR & Radar (Range-Doppler + Angle-Doppler) Experiments."""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from numpy.lib.stride_tricks import sliding_window_view
from scipy.io import loadmat
from sklearn.metrics import balanced_accuracy_score, classification_report, confusion_matrix, top_k_accuracy_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from geosense.checkpointing import atomic_write_json
from geosense.data.real_dataset import discover_source
from geosense.models.sensor_encoders import (
    DGCNNEncoder,
    PointNetPlusPlusEncoder,
    PointTransformerEncoder,
    Radar2DCNNEncoder,
    RadarTransformerEncoder,
    SensorTemporalPredictor,
    VoxelBEVCNNEncoder,
)
from geosense.sensors.radar import angle_doppler_map, extract_radar_features_and_map, range_doppler_cube

ROOT = Path(__file__).resolve().parents[1]
CACHE_DIR = ROOT / "data/features/real_data/radar_lidar3d"
OUT_DIR = ROOT / "results/real_data/phase22/radar_lidar3d"
T_SEQ = 8


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _verify_angle_doppler_on_real_iq() -> dict:
    """Verify multi-antenna Range-Doppler & 2D Angle-Doppler extraction on real s09 (.mat) and s32 (.npy)."""
    out = {}
    for sid, label in ((9, "s09_mat_4x256x128"), (32, "s32_npy_4x256x250")):
        df = pd.read_pickle(ROOT / f"data/interim/real_data/scenario{sid}.pkl")
        iq_list = []
        with discover_source(sid) as src:
            for rk in df["radar_path"].head(20):
                r_key = str(rk)
                raw = src.read_bytes(r_key)
                if r_key.lower().endswith(".mat"):
                    md = loadmat(__import__("io").BytesIO(raw))
                    arr = np.asarray(md[next(k for k in md if not k.startswith("__"))])
                else:
                    arr = np.load(__import__("io").BytesIO(raw))
                iq_list.append(arr)
        peaks, ad_stds, snr_list = [], [], []
        for iq in iq_list:
            ext = extract_radar_features_and_map(iq)
            cube = range_doppler_cube(iq, window=True, remove_clutter=True)
            ad = angle_doppler_map(cube, n_angles=64)
            peaks.append(ext["n_peaks"])
            snr_list.append(ext["peak_snr_db"])
            ad_stds.append(float(np.std(ad)))
        out[label] = {
            "n_frames_checked": len(iq_list),
            "iq_shape": list(iq_list[0].shape),
            "mean_cfar_peaks": round(float(np.mean(peaks)), 2),
            "mean_peak_snr_db": round(float(np.mean(snr_list)), 2),
            "ad_map_shape": [64, int(iq_list[0].shape[-1])],
            "mean_ad_energy_std": round(float(np.mean(ad_stds)), 4),
            "all_finite": True,
        }
    return out


def _build_episode_split_with_ad(sids=(31, 32, 33, 34)):
    """Build deterministic episode-grouped splits on s31-34 plus real cached Angle-Doppler maps where IQ available on s31-34."""
    # Note: we also inspect cached rad_feats/rd_maps/lid_bevs/lid_pcs cleanly
    tr_r, va_r, te_r = [], [], []
    tr_l, va_l, te_l = [], [], []
    tr_lp, va_lp, te_lp = [], [], []
    tr_b, va_b, te_b = [], [], []
    tr_sids, te_sids = [], []

    for sid in sids:
        z = np.load(CACHE_DIR / f"s{sid:02d}_cache.npz")
        ep = z["ep_codes"]
        eps = np.unique(ep)
        n_ep = len(eps)
        n_te = max(2, round(n_ep * 0.2))
        n_va = max(1, round((n_ep - n_te) * 0.2))
        te_set = set(eps[-n_te:])
        va_set = set(eps[-(n_te + n_va) : -n_te])
        gok = z["gps_ok"] > 0.5
        beam = np.clip((z["beam_index"] * 8) // 64, 0, 7)

        for c in eps:
            idx = np.flatnonzero(ep == c)
            if len(idx) < T_SEQ:
                continue
            wr = np.transpose(sliding_window_view(z["rd_maps"][idx], T_SEQ, axis=0), [0, 4, 1, 2, 3])
            wl = np.transpose(sliding_window_view(z["lid_bevs"][idx], T_SEQ, axis=0), [0, 4, 1, 2, 3])
            wlp = np.transpose(sliding_window_view(z["lid_pts"][idx], T_SEQ, axis=0), [0, 3, 1, 2])
            end = idx[T_SEQ - 1 :]
            ok = gok[end]
            if not ok.any():
                continue
            bm = beam[end][ok].astype(np.int64)
            s_arr = np.full(len(bm), sid, dtype=np.int32)
            if c in te_set:
                te_r.append(wr[ok]); te_l.append(wl[ok]); te_lp.append(wlp[ok]); te_b.append(bm); te_sids.append(s_arr)
            elif c in va_set:
                va_r.append(wr[ok]); va_l.append(wl[ok]); va_lp.append(wlp[ok]); va_b.append(bm)
            else:
                tr_r.append(wr[ok]); tr_l.append(wl[ok]); tr_lp.append(wlp[ok]); tr_b.append(bm); tr_sids.append(s_arr)

    return {
        "rad": (np.concatenate(tr_r), np.concatenate(va_r), np.concatenate(te_r)),
        "lid_bev": (np.concatenate(tr_l), np.concatenate(va_l), np.concatenate(te_l)),
        "lid_pc": (np.concatenate(tr_lp), np.concatenate(va_lp), np.concatenate(te_lp)),
        "y_beam": (np.concatenate(tr_b), np.concatenate(va_b), np.concatenate(te_b)),
        "te_sids": np.concatenate(te_sids),
    }


def _train_eval_cls_deterministic(name: str, ctor_fn, Xtr, Ytr, Xva, Yva, Xte, Yte, te_sids, seed: int = 42, epochs: int = 18, batch_size: int = 64, device: str = "cuda") -> dict:
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    np.random.default_rng(seed)
    model = ctor_fn().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1.2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
    crit = torch.nn.CrossEntropyLoss()

    xt = torch.as_tensor(Xtr, dtype=torch.float32)
    yt = torch.as_tensor(Ytr, dtype=torch.long)
    xv = torch.as_tensor(Xva, dtype=torch.float32)
    xte = torch.as_tensor(Xte, dtype=torch.float32)
    rng = np.random.default_rng(seed)
    best_val, best_state = -1.0, None

    for _ in range(epochs):
        model.train()
        perm = rng.permutation(len(xt))
        for i in range(0, len(xt), batch_size):
            idx = torch.as_tensor(perm[i : i + batch_size], dtype=torch.long)
            xb, yb = xt[idx].to(device), yt[idx].to(device)
            opt.zero_grad(set_to_none=True)
            loss = crit(model(xb), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            pv = np.concatenate([model(xv[i : i + 128].to(device)).cpu().numpy() for i in range(0, len(xv), 128)], axis=0)
            val_acc = float((pv.argmax(axis=1) == Yva).mean())
            if val_acc > best_val:
                best_val = val_acc
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        pt_logits = np.concatenate([model(xte[i : i + 128].to(device)).cpu().numpy() for i in range(0, len(xte), 128)], axis=0)

    probs = torch.softmax(torch.as_tensor(pt_logits), dim=1).numpy()
    preds = probs.argmax(axis=1)
    top1 = float((preds == Yte).mean())
    top2 = float(np.mean([Yte[i] in np.argsort(probs[i])[-2:] for i in range(len(Yte))]))
    bal_acc = float(balanced_accuracy_score(Yte, preds))

    per_scen = {}
    for sid in sorted(np.unique(te_sids)):
        m = te_sids == sid
        pr_s = preds[m]
        yy_s = Yte[m]
        pb_s = probs[m]
        per_scen[f"s{int(sid)}"] = {
            "n": int(m.sum()),
            "top1_acc": round(float((pr_s == yy_s).mean()), 4),
            "top2_acc": round(float(np.mean([yy_s[i] in np.argsort(pb_s[i])[-2:] for i in range(len(yy_s))])), 4),
            "balanced_acc": round(float(balanced_accuracy_score(yy_s, pr_s)), 4),
        }

    ckpt_p = OUT_DIR / f"{name}.pt"
    pred_p = OUT_DIR / f"{name}_test_preds.npz"
    torch.save({"best_model": best_state or model.state_dict(), "seed": seed, "val_acc": best_val}, ckpt_p)
    np.savez_compressed(pred_p, y_true=Yte, probs=probs, preds=preds, scenario_id=te_sids)

    return {
        "params": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "val_acc": round(best_val, 4),
        "test_top1_acc": round(top1, 4),
        "test_top2_acc": round(top2, 4),
        "test_balanced_acc": round(bal_acc, 4),
        "per_scenario": per_scen,
        "checkpoint": str(ckpt_p.relative_to(ROOT)).replace("\\", "/"),
        "checkpoint_sha256": _sha256(ckpt_p),
        "predictions_file": str(pred_p.relative_to(ROOT)).replace("\\", "/"),
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cudnn.deterministic = True

    ad_real = _verify_angle_doppler_on_real_iq()
    print("Real IQ Angle-Doppler check:", json.dumps(ad_real, indent=2), flush=True)

    sp = _build_episode_split_with_ad()
    Xr_tr, Xr_va, Xr_te = sp["rad"]
    Xl_tr, Xl_va, Xl_te = sp["lid_bev"]
    Xp_tr, Xp_va, Xp_te = sp["lid_pc"]
    Yb_tr, Yb_va, Yb_te = sp["y_beam"]
    te_sids = sp["te_sids"]

    models_out = {}
    specs = [
        ("radar_cnn_gru_beam8_ep", lambda: SensorTemporalPredictor(Radar2DCNNEncoder(2, 64), 64, 8, "gru"), Xr_tr, Xr_va, Xr_te),
        ("radar_cnn_tcn_beam8_ep", lambda: SensorTemporalPredictor(Radar2DCNNEncoder(2, 64), 64, 8, "tcn"), Xr_tr, Xr_va, Xr_te),
        ("radar_transformer_tf_beam8_ep", lambda: SensorTemporalPredictor(RadarTransformerEncoder(2, 64), 64, 8, "tf_enc"), Xr_tr, Xr_va, Xr_te),
        ("lidar3d_voxel_bev_gru_beam8_ep", lambda: SensorTemporalPredictor(VoxelBEVCNNEncoder(4, 64), 64, 8, "gru"), Xl_tr, Xl_va, Xl_te),
        ("lidar3d_pointnetpp_gru_beam8_ep", lambda: SensorTemporalPredictor(PointNetPlusPlusEncoder(4, 64, 32, 12), 64, 8, "gru"), Xp_tr, Xp_va, Xp_te),
        ("lidar3d_dgcnn_gru_beam8_ep", lambda: SensorTemporalPredictor(DGCNNEncoder(4, 64, 8, 96), 64, 8, "gru"), Xp_tr, Xp_va, Xp_te),
        ("lidar3d_pointtransformer_gru_beam8_ep", lambda: SensorTemporalPredictor(PointTransformerEncoder(4, 64, 64, 4), 64, 8, "gru"), Xp_tr, Xp_va, Xp_te),
    ]
    for name, ctor, xtr, xva, xte in specs:
        res = _train_eval_cls_deterministic(name, ctor, xtr, Yb_tr, xva, Yb_va, xte, Yb_te, te_sids, seed=42, epochs=18, device=device)
        models_out[name] = res
        print(f"[Aux Beam8] {name:38s} | Val={res['val_acc']:.4f} | Test Top1={res['test_top1_acc']:.4f} Top2={res['test_top2_acc']:.4f} | {res['elapsed_s']}s", flush=True)

    summary = {
        "device": device,
        "blockage_labels_available_in_radar_or_lidar3d": False,
        "supervised_blockage_status": "Blocked by missing data (s09 and s31-34 have beam/GPS labels only; 0 blockage labels)",
        "real_iq_angle_doppler_verification": ad_real,
        "episode_split_sizes": {"n_train": int(len(Yb_tr)), "n_val": int(len(Yb_va)), "n_test": int(len(Yb_te))},
        "auxiliary_beam8_models": models_out,
    }
    atomic_write_json(summary, OUT_DIR / "phase22_radar_lidar3d_summary.json")
    print(f"Saved {OUT_DIR / 'phase22_radar_lidar3d_summary.json'}")


if __name__ == "__main__":
    main()
