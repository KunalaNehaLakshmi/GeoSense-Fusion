"""Phase 0.1: Re-score all stored phase22 *_test_preds.npz using standardized blockage_metrics."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from geosense.checkpointing import atomic_write_json
from geosense.decision.handoff import HandoffConfig, blockage_events
from geosense.evaluation.blockage_metrics import (
    block_bootstrap_ci,
    classification_summary,
    event_level_handoff_summary,
    recall_at_fa_per_min,
    recall_by_lead_time,
)
from geosense.experiments.ledger import append_ledger_row

ROOT = Path(__file__).resolve().parents[1]
P22 = ROOT / "results/real_data/phase22"
OUT_DIR = ROOT / "results/real_data/phase0"
LEDGER = ROOT / "results/experiment_ledger.csv"


def _pick_lidar_episodes(episodes: list[pd.DataFrame], max_rows: int = 15000) -> list[pd.DataFrame]:
    pos_eps = [ep for ep in episodes if (ep["blocked"] == 1).any()]
    neg_eps = [ep for ep in episodes if not (ep["blocked"] == 1).any()]
    picked, tot = [], 0
    for ep in pos_eps + neg_eps:
        if len(ep) > max_rows and not picked:
            picked.append(ep.iloc[:max_rows].copy())
            break
        if tot + len(ep) <= max_rows:
            picked.append(ep)
            tot += len(ep)
    return picked


def _build_unified_alignment(split_dir: Path) -> tuple[dict[int, pd.DataFrame], int]:
    eps = pd.read_pickle(split_dir / "test_episodes.pkl")
    seq_map = {}
    n_events = 0
    for ep in eps:
        seq_code = int(ep["seq"].iloc[0])
        seq_map[seq_code] = ep.reset_index(drop=True)
        evs = blockage_events(ep["t_sec"].to_numpy(), (ep["blocked"] == 1).to_numpy())
        n_events += sum(1 for st, _ in evs if st > 0)
    return seq_map, n_events


def _build_lidar2d_alignment() -> tuple[list[tuple[pd.DataFrame, np.ndarray]], int, int]:
    """Reconstruct exact window alignment used by scripts/phase22_lidar2d.py."""
    items = []
    n_ev_subset = 0
    n_ev_full_s24_s27 = 0
    T_SEQ = 10
    for sid in (24, 27):
        z = np.load(ROOT / f"data/features/real_data/lidar2d_cache/s{sid:02d}_lidar2d.npz")
        all_eps = pd.read_pickle(ROOT / f"data/processed/real_data/scenario{sid}_episodes.pkl")
        for fe in all_eps:
            evs = blockage_events(fe["t_sec"].to_numpy(), (fe["blocked"] == 1).to_numpy())
            n_ev_full_s24_s27 += sum(1 for st, _ in evs if st > 0)
        picked = _pick_lidar_episodes(all_eps, max_rows=15000)
        df_sub = pd.concat(picked, ignore_index=True)
        ep_codes, blk, y = z["ep_codes"], z["blocked"], z["y"]
        # Recompute per-episode local offsets matching phase22_lidar2d._build_windows_with_meta
        # Locate picked episodes sequentially inside df_sub
        pos = 0
        df_eps = []
        for p_ep in picked:
            L = len(p_ep)
            df_eps.append(p_ep.reset_index(drop=True))
            evs = blockage_events(p_ep["t_sec"].to_numpy(), (p_ep["blocked"] == 1).to_numpy())
            n_ev_subset += sum(1 for st, _ in evs if st > 0)
            pos += L
        assert pos == len(blk)
        uniq_c = []
        for v in ep_codes:
            if not uniq_c or uniq_c[-1] != v:
                uniq_c.append(v)
        assert len(uniq_c) == len(df_eps)
        for p_ep, c in zip(df_eps, uniq_c):
            idx = np.flatnonzero(ep_codes == c)
            if len(idx) < T_SEQ:
                continue
            end = idx[T_SEQ - 1 :]
            keep = (blk[end] == 0) & ~np.isnan(y[end]).all(axis=1)
            if keep.any():
                local_end = np.flatnonzero(keep) + (T_SEQ - 1)
                items.append((p_ep, local_end))
    return items, n_ev_subset, n_ev_full_s24_s27


def _eval_unified_npz(npz_path: Path, seq_map: dict[int, pd.DataFrame], thrs: list[float], ho_thr: float | None = None) -> dict:
    z = np.load(npz_path, allow_pickle=True)
    y_true = z["y_true"]
    probs = z["probs"]
    meta = z["meta"]
    ep_ids = meta[:, 0]

    ho_episodes = []
    lt_episodes = []
    # Preserve order in meta
    uniq_seqs = []
    for s in ep_ids:
        if not uniq_seqs or uniq_seqs[-1] != int(s):
            uniq_seqs.append(int(s))
    for sc in uniq_seqs:
        m = ep_ids == sc
        ep_df = seq_map[sc]
        t_s = ep_df["t_sec"].to_numpy(dtype=np.float64)
        blk = (ep_df["blocked"].to_numpy() == 1)
        risk = np.zeros(len(ep_df), dtype=np.float64)
        pr1 = np.zeros(len(ep_df), dtype=np.float64)
        em = np.zeros(len(ep_df), dtype=bool)
        end_idx = meta[m, 1].astype(int)
        # Note: use probs.max(axis=1) for handoff risk matching phase22_unified_fusion._run_handoff_suite
        risk[end_idx] = probs[m].max(axis=1)
        risk[blk] = 0.0
        pr1[end_idx] = probs[m, 1]
        em[end_idx] = True
        ho_episodes.append((t_s, risk, blk))
        lt_episodes.append((t_s, blk, pr1, em))

    # Also compute max-risk lead-time recall vs y_1 lead-time recall
    lt_max_episodes = [(t_s, blk, ho_r, em) for (t_s, blk, _, em), (_, ho_r, _) in zip(lt_episodes, ho_episodes)]

    res = {}
    for h_i, hc in enumerate(("y_0.5", "y_1", "y_2")):
        res[hc] = classification_summary(y_true[:, h_i], probs[:, h_i], threshold=float(thrs[h_i]))

    res["y_1_block_ci95"] = block_bootstrap_ci(y_true[:, 1], probs[:, 1], episode_ids=ep_ids, n_blocks=20, n_boot=300, seed=42)
    res["recall_at_fa_per_min"] = recall_at_fa_per_min(
        y_true[:, 1], probs[:, 1], ho_episodes, targets_fa_per_min=(2.0, 6.0),
        thr_grid=np.round(np.linspace(0.05, 0.99, 25), 4),
    )
    use_thr = float(ho_thr) if ho_thr is not None else float(thrs[1])
    res["handoff_at_thr"] = event_level_handoff_summary(ho_episodes, HandoffConfig(risk_threshold=use_thr))
    res["lead_time_recall_y1_prob"] = recall_by_lead_time(lt_episodes, threshold=float(thrs[1]))
    res["lead_time_recall_max_risk"] = recall_by_lead_time(lt_max_episodes, threshold=use_thr)
    return res


def _eval_lidar2d_npz(npz_path: Path, items: list[tuple[pd.DataFrame, np.ndarray]], thrs: list[float], ho_thr: float) -> dict:
    z = np.load(npz_path, allow_pickle=True)
    y_true = z["y_true"]
    probs = z["probs"]

    offset = 0
    ep_ids = np.zeros(len(y_true), dtype=np.int64)
    ho_episodes = []
    lt_max_episodes = []
    for eid, (p_ep, local_end) in enumerate(items):
        k = len(local_end)
        ep_ids[offset : offset + k] = eid
        t_s = p_ep["t_sec"].to_numpy(dtype=np.float64)
        blk = (p_ep["blocked"].to_numpy() == 1)
        risk = np.zeros(len(p_ep), dtype=np.float64)
        em = np.zeros(len(p_ep), dtype=bool)
        risk[local_end] = probs[offset : offset + k].max(axis=1)
        risk[blk] = 0.0
        em[local_end] = True
        ho_episodes.append((t_s, risk, blk))
        lt_max_episodes.append((t_s, blk, risk, em))
        offset += k
    assert offset == len(y_true), f"{offset} != {len(y_true)} for {npz_path.name}"

    res = {}
    for h_i, hc in enumerate(("y_0.5", "y_1", "y_2")):
        res[hc] = classification_summary(y_true[:, h_i], probs[:, h_i], threshold=float(thrs[h_i]))
    res["y_1_block_ci95"] = block_bootstrap_ci(y_true[:, 1], probs[:, 1], episode_ids=ep_ids, n_blocks=20, n_boot=300, seed=42)
    res["recall_at_fa_per_min"] = recall_at_fa_per_min(
        y_true[:, 1], probs[:, 1], ho_episodes, targets_fa_per_min=(2.0, 6.0),
        thr_grid=np.round(np.linspace(0.05, 0.99, 25), 4),
    )
    res["handoff_at_thr"] = event_level_handoff_summary(ho_episodes, HandoffConfig(risk_threshold=float(ho_thr)))
    res["lead_time_recall_max_risk"] = recall_by_lead_time(lt_max_episodes, threshold=float(ho_thr))
    return res


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    uni_sum = json.loads((P22 / "unified/phase22_unified_summary.json").read_text(encoding="utf-8"))
    l2d_sum = json.loads((P22 / "lidar2d/phase22_lidar2d_summary.json").read_text(encoding="utf-8"))

    mm6_map, mm6_events = _build_unified_alignment(ROOT / "data/splits/real_data/multimodal_6_scenarios_v2")
    all11_map, all11_events = _build_unified_alignment(ROOT / "data/splits/real_data/all_11_scenarios_sensor")
    l2d_items, l2d_sub_ev, l2d_full_ev = _build_lidar2d_alignment()

    # Map saved thresholds
    uni_thrs = {}
    for name, info in uni_sum["mm6_experiments"].items():
        uni_thrs[(name, 0)] = (info["val_thrs"], None)
    for run in uni_sum["champion_3seed_runs"]:
        uni_thrs[(run["exp_name"], run["seed"])] = (run["val_thrs"], uni_sum["champion_handoff_seed0"]["val_thr_cost"])
    for name, info in uni_sum["all11_sensor_experiments"].items():
        uni_thrs[(name, 0)] = (info["val_thrs"], None)

    l2d_thrs = {}
    for name, info in l2d_sum["seed0_all"].items():
        l2d_thrs[(name, 0)] = (info["val_thresholds"], info.get("val_handoff_thr", 0.5))
    for name, d in l2d_sum["multi_seed_top2"].items():
        for r in d["seeds"]:
            l2d_thrs[(name, r["seed"])] = (r["val_thresholds"], r.get("val_handoff_thr", 0.5))

    report = {
        "event_counts": {
            "mm6_test_21_24": mm6_events,
            "all11_test_21_24_27": all11_events,
            "lidar2d_subset_24_27": l2d_sub_ev,
            "lidar2d_full_24_27": l2d_full_ev,
        },
        "unified": {},
        "lidar2d": {},
        "auxiliary_non_blockage_ignored": [p.name for p in sorted((P22 / "radar_lidar3d").glob("*_test_preds.npz"))],
    }

    print("=== PHASE 0.1 RE-SCORE: UNIFIED ===")
    for npz_p in sorted((P22 / "unified").glob("*_test_preds.npz")):
        stem = npz_p.stem.replace("_test_preds", "")
        base, s_str = stem.rsplit("_s", 1)
        sd = int(s_str)
        thrs, ho_thr = uni_thrs[(base, sd)]
        seq_map = all11_map if base.startswith("all11_") else mm6_map
        res = _eval_unified_npz(npz_p, seq_map, thrs, ho_thr)
        report["unified"][stem] = res
        append_ledger_row(
            LEDGER, f"phase22_rescore_{stem}", {"npz": str(npz_p.relative_to(ROOT))}, sd,
            "all11_test_21_24_27" if base.startswith("all11_") else "mm6_test_21_24",
            {"y05_pr": res["y_0.5"]["pr_auc"], "y1_pr": res["y_1"]["pr_auc"], "y2_pr": res["y_2"]["pr_auc"], "y1_ece": res["y_1"]["ece"]},
            notes="Phase 0.1 rescore of stored Phase 22 predictions", repo_root=ROOT,
        )
        print(f"  {stem:38s} | y1_PR={res['y_1']['pr_auc']:.4f} (CI {res['y_1_block_ci95']['ci95']}) | "
              f"y2_PR={res['y_2']['pr_auc']:.4f} | FA<=2 R={res['recall_at_fa_per_min']['fa_le_2_per_min']['frame_recall']:.3f} | "
              f"LT(<0.5/0.5-1/1-2)={res['lead_time_recall_max_risk']['<0.5s']['frame_recall']}/{res['lead_time_recall_max_risk']['0.5-1s']['frame_recall']}/{res['lead_time_recall_max_risk']['1-2s']['frame_recall']}")

    print("\n=== PHASE 0.1 RE-SCORE: 2D LIDAR ===")
    for npz_p in sorted((P22 / "lidar2d").glob("*_test_preds.npz")):
        stem = npz_p.stem.replace("_test_preds", "")
        base, s_str = stem.rsplit("_s", 1)
        sd = int(s_str)
        thrs, ho_thr = l2d_thrs[(base, sd)]
        res = _eval_lidar2d_npz(npz_p, l2d_items, thrs, ho_thr)
        report["lidar2d"][stem] = res
        append_ledger_row(
            LEDGER, f"phase22_rescore_{stem}", {"npz": str(npz_p.relative_to(ROOT))}, sd,
            "lidar2d_test_24_27",
            {"y05_pr": res["y_0.5"]["pr_auc"], "y1_pr": res["y_1"]["pr_auc"], "y2_pr": res["y_2"]["pr_auc"], "y1_ece": res["y_1"]["ece"]},
            notes="Phase 0.1 rescore of stored Phase 22 predictions", repo_root=ROOT,
        )
        print(f"  {stem:32s} | y1_PR={res['y_1']['pr_auc']:.4f} (CI {res['y_1_block_ci95']['ci95']}) | "
              f"y2_PR={res['y_2']['pr_auc']:.4f} | FA<=2 R={res['recall_at_fa_per_min']['fa_le_2_per_min']['frame_recall']:.3f}")

    # Check baseline reproduction tolerances
    fus_3 = [report["unified"][f"mm6_all_gated_tcn_d48_s{s}"]["y_1"]["pr_auc"] for s in (0, 1, 2)]
    l2d_3 = [report["lidar2d"][f"lidar2d_bev_cnn_gru_s{s}"]["y_1"]["pr_auc"] for s in (0, 1, 2)]
    checks = {
        "fusion_y1_mean_std": [round(float(np.mean(fus_3)), 4), round(float(np.std(fus_3)), 4)],
        "camera_only_y1": report["unified"]["mm6_camera_only_s0"]["y_1"]["pr_auc"],
        "power_only_y1": report["unified"]["mm6_power_only_s0"]["y_1"]["pr_auc"],
        "lidar2d_bev_y1_mean_std": [round(float(np.mean(l2d_3)), 4), round(float(np.std(l2d_3)), 4)],
    }
    report["baseline_reproduction_checks"] = checks
    print("\n=== BASELINE REPRODUCTION SUMMARY ===")
    print(json.dumps(checks, indent=2))
    atomic_write_json(report, OUT_DIR / "baseline_rescore.json")


if __name__ == "__main__":
    main()
