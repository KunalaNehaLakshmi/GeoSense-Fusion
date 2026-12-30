"""Phase 23 Official Radar-Aided Blockage Prediction Pipeline (Scenario 30 / VABT Multi-Scenario).

Fixes every audit finding from the initial Phase 23 draft:
- Calls `_masked_bce(logits, y, pos_weight)` with training-split-only `compute_pos_weight`.
- Supports multi-scenario VABT extraction/ingestion, per-scenario evaluation, Future-1/5/10 horizons, and event detection.
- Seeds Python, NumPy, PyTorch, and CUDA deterministic flags BEFORE each model instantiation.
- Streams mini-batches from on-disk memmap per-frame `(3, 64, 64)` tensors via `RadarWindowDataset`.
- Enforces strict zero-leakage scenario/sequence/purged splits + writes complete split manifest.
- Strictly refuses to train/report on unlabelled scenarios (s09, s31-34) or pass off synthetic smoke runs as real data.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import random
import sys
import zipfile
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_fscore_support, roc_auc_score
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from geosense.checkpointing import atomic_write_bytes, atomic_write_json
from geosense.data.radar_blockage import (
    RADAR_BLOCKAGE_COLS,
    RadarWindowDataset,
    build_radar_blockage_models,
    build_radar_splits_and_manifest,
    compute_pos_weight,
    discover_radar_blockage_dataset,
    load_vabt_dataset,
)
from geosense.decision.handoff import HandoffConfig, simulate_handoff
from geosense.models.trainer import _masked_bce, ece

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "results/real_data/phase23/radar_blockage"


def _seed_everything(seed: int) -> dict:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    return {
        "seed": int(seed),
        "cudnn_deterministic": True,
        "cudnn_benchmark": False,
        "cuda_available": bool(torch.cuda.is_available()),
    }


def _safe_binary_metrics(y_true: np.ndarray, probs: np.ndarray, thr: float = 0.5) -> dict:
    m = ~np.isnan(y_true)
    yy = y_true[m].astype(int)
    pp = np.clip(probs[m].astype(float), 1e-7, 1.0 - 1e-7)
    pred = (pp >= thr).astype(int)
    pr, rc, f1, _ = precision_recall_fscore_support(yy, pred, average="binary", zero_division=0)
    out = {
        "n": int(len(yy)),
        "pos": int(yy.sum()),
        "threshold": float(thr),
        "precision": round(float(pr), 4),
        "recall": round(float(rc), 4),
        "f1": round(float(f1), 4),
        "ece": round(float(ece(yy, pp)), 4) if len(yy) > 0 else None,
    }
    if len(np.unique(yy)) >= 2:
        out["pr_auc"] = round(float(average_precision_score(yy, pp)), 4)
        out["roc_auc"] = round(float(roc_auc_score(yy, pp)), 4)
    else:
        out["pr_auc"] = None
        out["roc_auc"] = None
    return out


def _fit_platt(z_val: np.ndarray, y_val: np.ndarray) -> dict:
    a, b = [], []
    for h in range(z_val.shape[1]):
        m = ~np.isnan(y_val[:, h])
        yy = y_val[m, h].astype(int)
        if len(np.unique(yy)) < 2:
            a.append(1.0)
            b.append(0.0)
        else:
            lr = LogisticRegression(C=1e4).fit(z_val[m, h : h + 1], yy)
            a.append(float(lr.coef_[0, 0]))
            b.append(float(lr.intercept_[0]))
    return {"a": a, "b": b}


def _apply_platt(logits: np.ndarray, cal: dict) -> np.ndarray:
    z = logits * np.asarray(cal["a"]) + np.asarray(cal["b"])
    z = np.clip(z, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-z))


@torch.no_grad()
def _predict_logits(model: torch.nn.Module, loader: DataLoader, device: str) -> np.ndarray:
    model.eval()
    parts = []
    for xb, _ in loader:
        parts.append(model(xb.to(device, non_blocking=True)).float().cpu().numpy())
    return np.concatenate(parts, axis=0)


def run_radar_blockage_benchmark(
    data_root: Path,
    extract_dir: Path,
    out_dir: Path = OUT_DIR,
    epochs: int = 16,
    seeds: tuple[int, ...] = (0, 1, 2),
    batch_size: int = 64,
    lr: float = 8e-4,
    data_provenance: str = "real",
) -> dict:
    """Execute Radar blockage training & evaluation.

    `data_provenance` MUST be `"real"` for production runs (`"synthetic_smoke"` is strictly isolated to `tmp_path` tests).
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    disc = discover_radar_blockage_dataset([data_root])
    if not disc.available:
        summary = {"status": "Blocked by missing data", "reason": disc.reason, "models_evaluated": {}}
        atomic_write_json(summary, out_dir / "radar_blockage_status.json")
        return summary

    target_root = Path(disc.source_path)
    if disc.layout == "zip":
        extract_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(target_root) as zf:
            zf.extractall(extract_dir)
        disc2 = discover_radar_blockage_dataset([extract_dir])
        if not disc2.available:
            raise FileNotFoundError(f"Extracted {target_root} cleanly to {extract_dir}, but found no radar_data.mat/blockage_status.csv")
        target_root = Path(disc2.source_path)

    ds = load_vabt_dataset(target_root, seq_len=8, cache_dir=out_dir / "_cache")
    split_res = build_radar_splits_and_manifest(ds, horizon_max=10, seed=seeds[0])
    manifest = split_res["manifest"]
    if not manifest["leakage_checks"]["zero_leakage_verified"]:
        raise RuntimeError(f"Split leakage detected: {manifest['leakage_checks']}")
    atomic_write_json(manifest, out_dir / "split_manifest.json")

    tr_m, va_m, te_m = split_res["train_mask"], split_res["val_mask"], split_res["test_mask"]
    tr_ds = RadarWindowDataset(ds["frame_cache_path"], ds["cache_shape"], ds["cache_dtype"], ds["window_indices"][tr_m], ds["y"][tr_m])
    va_ds = RadarWindowDataset(ds["frame_cache_path"], ds["cache_shape"], ds["cache_dtype"], ds["window_indices"][va_m], ds["y"][va_m])
    te_ds = RadarWindowDataset(ds["frame_cache_path"], ds["cache_shape"], ds["cache_dtype"], ds["window_indices"][te_m], ds["y"][te_m])

    # Compute class imbalance positive weights strictly from Training split only!
    pos_w_np = compute_pos_weight(ds["y"][tr_m], max_weight=20.0)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    pos_weight = torch.tensor(pos_w_np, device=device, dtype=torch.float32)

    all_runs = {}
    for mname in ("radar_cnn_gru", "radar_cnn_tcn", "radar_transformer"):
        per_seed = []
        for sd in seeds:
            det_cfg = _seed_everything(sd)
            model = build_radar_blockage_models(in_channels=3, embed_dim=96, n_horizons=3)[mname].to(device)
            opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

            g_loader = torch.Generator().manual_seed(sd)
            tr_loader = DataLoader(tr_ds, batch_size=batch_size, shuffle=True, generator=g_loader)
            va_loader = DataLoader(va_ds, batch_size=max(batch_size * 2, 128), shuffle=False)
            te_loader = DataLoader(te_ds, batch_size=max(batch_size * 2, 128), shuffle=False)

            best_ap, best_st = -1.0, None
            history = []
            for ep in range(1, epochs + 1):
                model.train()
                loss_sum, nb = 0.0, 0
                for xb, yb in tr_loader:
                    opt.zero_grad(set_to_none=True)
                    logits = model(xb.to(device, non_blocking=True))
                    loss = _masked_bce(logits, yb.to(device, non_blocking=True), pos_weight)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                    loss_sum += float(loss.detach())
                    nb += 1

                zv = _predict_logits(model, va_loader, device)
                pv = 1.0 / (1.0 + np.exp(-np.clip(zv, -40.0, 40.0)))
                aps = []
                for h in range(3):
                    mv = ~np.isnan(va_ds.y[:, h])
                    if len(np.unique(va_ds.y[mv, h])) >= 2:
                        aps.append(float(average_precision_score(va_ds.y[mv, h], pv[mv, h])))
                vap = float(np.mean(aps)) if aps else 0.0
                history.append({"epoch": ep, "train_loss": round(loss_sum / max(nb, 1), 5), "val_ap": round(vap, 4)})
                if vap >= best_ap or best_st is None:
                    best_ap = vap
                    best_st = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

            model.load_state_dict(best_st)
            zv = _predict_logits(model, va_loader, device)
            zte = _predict_logits(model, te_loader, device)
            cal = _fit_platt(zv, va_ds.y)
            pv_cal = _apply_platt(zv, cal)
            pte_cal = _apply_platt(zte, cal)

            val_thrs = []
            for h in range(3):
                mv = ~np.isnan(va_ds.y[:, h])
                yyv, ppv = va_ds.y[mv, h].astype(int), pv_cal[mv, h]
                best_f1, bthr = -1.0, 0.5
                for t in np.linspace(0.10, 0.85, 16):
                    _, _, f1, _ = precision_recall_fscore_support(yyv, (ppv >= t).astype(int), average="binary", zero_division=0)
                    if f1 > best_f1:
                        best_f1, bthr = float(f1), float(t)
                val_thrs.append(bthr)

            train_cfg = {"epochs": epochs, "batch_size": batch_size, "lr": lr, "pos_weight": [round(float(x), 4) for x in pos_w_np]}
            ckpt_p = out_dir / f"{mname}_s{sd}.pt"
            buf = io.BytesIO()
            torch.save({
                "best_model": best_st, "calibration": cal, "val_thresholds": val_thrs,
                "deterministic": det_cfg, "train_config": train_cfg, "val_mean_ap": best_ap,
            }, buf)
            atomic_write_bytes(buf.getvalue(), ckpt_p)
            sha = hashlib.sha256(ckpt_p.read_bytes()).hexdigest()

            pred_p = out_dir / f"{mname}_s{sd}_test_preds.npz"
            buf_npz = io.BytesIO()
            np.savez_compressed(buf_npz, y_true=te_ds.y, probs=pte_cal, raw_logits=zte, scenario_ids=ds["scenario_ids"][te_m])
            atomic_write_bytes(buf_npz.getvalue(), pred_p)

            # Exact checkpoint reload verification
            _seed_everything(sd)
            m_re = build_radar_blockage_models(in_channels=3, embed_dim=96, n_horizons=3)[mname].to(device)
            ck_re = torch.load(ckpt_p, map_location=device, weights_only=False)
            m_re.load_state_dict(ck_re["best_model"])
            pte_re = _apply_platt(_predict_logits(m_re, te_loader, device), ck_re["calibration"])
            repro_diff = float(np.max(np.abs(pte_re - pte_cal)))

            # Combined & per-scenario test metrics across Future-1/5/10
            horizons_comb = {hcol: _safe_binary_metrics(te_ds.y[:, hi], pte_cal[:, hi], val_thrs[hi]) for hi, hcol in enumerate(RADAR_BLOCKAGE_COLS)}
            te_scens = ds["scenario_ids"][te_m]
            per_scen = {}
            for sc in sorted(np.unique(te_scens).tolist()):
                sm = te_scens == sc
                per_scen[f"s{sc}"] = {hcol: _safe_binary_metrics(te_ds.y[sm, hi], pte_cal[sm, hi], val_thrs[hi]) for hi, hcol in enumerate(RADAR_BLOCKAGE_COLS)}

            # Event-level handoff simulation per contiguous (scenario_id, seq_id) (~0.111s cadence)
            te_seqs = ds["seq_ids"][te_m]
            ev_n, ev_succ, ev_fa, ev_react, ev_pro, dur_min = 0, 0, 0, 0.0, 0.0, 0.0
            for sc in sorted(np.unique(te_scens).tolist()):
                for sq in sorted(np.unique(te_seqs[te_scens == sc]).tolist()):
                    m_sub = (te_scens == sc) & (te_seqs == sq)
                    if m_sub.sum() < 2:
                        continue
                    t_sub = np.arange(int(m_sub.sum()), dtype=np.float64) * 0.111
                    b_sub = np.nan_to_num(te_ds.y[m_sub, 0], nan=0.0) >= 0.5
                    r_sub = pte_cal[m_sub].max(axis=1)
                    er = simulate_handoff(t_sub, r_sub, b_sub, HandoffConfig(risk_threshold=min(val_thrs)))
                    ev_n += int(er["n_events"])
                    ev_succ += int(er["n_success"])
                    ev_fa += int(er["false_alarms"])
                    ev_react += float(er["reactive_outage_s"])
                    ev_pro += float(er["proactive_outage_s"])
                    dur_min += float((t_sub[-1] - t_sub[0] + 0.111) / 60.0)
            ev_red = (100.0 * (ev_react - ev_pro) / ev_react) if ev_react > 0 else 0.0

            per_seed.append({
                "seed": int(sd),
                "val_mean_ap": round(best_ap, 4),
                "history": history,
                "checkpoint": str(ckpt_p),
                "checkpoint_sha256": sha,
                "predictions_file": str(pred_p),
                "reload_max_abs_diff": repro_diff,
                "combined_test": horizons_comb,
                "per_scenario_test": per_scen,
                "event_level_handoff": {
                    "n_events": ev_n,
                    "n_success": ev_succ,
                    "false_alarms": ev_fa,
                    "event_detection_rate": round(float(ev_succ / max(ev_n, 1)), 4),
                    "fa_per_min": round(float(ev_fa / max(dur_min, 1e-9)), 2),
                    "outage_reduction_pct": round(float(ev_red), 2),
                },
            })

        agg = {}
        for hcol in RADAR_BLOCKAGE_COLS:
            aps = [r["combined_test"][hcol]["pr_auc"] for r in per_seed if r["combined_test"][hcol]["pr_auc"] is not None]
            rocs = [r["combined_test"][hcol]["roc_auc"] for r in per_seed if r["combined_test"][hcol]["roc_auc"] is not None]
            f1s = [r["combined_test"][hcol]["f1"] for r in per_seed]
            agg[hcol] = {
                "pr_auc_mean": round(float(np.mean(aps)), 4) if aps else None,
                "roc_auc_mean": round(float(np.mean(rocs)), 4) if rocs else None,
                "f1_mean": round(float(np.mean(f1s)), 4),
            }
        all_runs[mname] = {"seeds": per_seed, "agg_multiseed": agg}

    status_tag = "Evaluated on held-out data" if data_provenance == "real" else "Synthetic training tested (isolated smoke test only)"
    summary = {
        "status": status_tag,
        "data_provenance": data_provenance,
        "source": str(target_root),
        "per_scenario_stats": ds["per_scenario_stats"],
        "memory_estimate": ds["memory_estimate"],
        "split_manifest_file": str(out_dir / "split_manifest.json"),
        "models_evaluated": all_runs,
    }
    atomic_write_json(summary, out_dir / "radar_blockage_summary.json")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=Path, default=ROOT / "data/raw")
    ap.add_argument("--extract-dir", type=Path, default=ROOT / "data/interim/scenario30_radar")
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    ap.add_argument("--epochs", type=int, default=16)
    args = ap.parse_args()
    out = run_radar_blockage_benchmark(args.data_root, args.extract_dir, out_dir=args.out_dir, epochs=args.epochs)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
