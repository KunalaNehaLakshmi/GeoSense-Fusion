"""End-to-end synthetic benchmark: trains every configuration, evaluates on held-out splits, runs the
handoff-outage simulation with thresholds tuned on VALIDATION sequences only, writes JSON + Markdown.

Everything here is on SYNTHETIC data - it validates the pipeline and the relative value of its parts under a
controlled generator.  It is NOT a claim about DeepSense6G / real-world accuracy."""
from __future__ import annotations
import json, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from ..checkpointing import atomic_write_json
from ..decision.handoff import HandoffConfig, simulate_handoff, oracle_risk
from ..models.fusion_model import FusionTemporalModel, count_parameters, inference_latency_ms
from ..models.trainer import (TrainConfig, _window_availability, build_arrays, drop_modalities, export_model, fit, horizon_metrics, predict_proba)
from ..processing.sequence import GEOM_FEATS
from .dataset import SPECS, ensure_sequence

T = 10
POW = ["pow_level", "pow_d1", "pow_mean5", "pow_std5", "pow_drop"]
MODS = {
    "geom_fused": [f"fus_{f}" for f in GEOM_FEATS],
    "geom_cam": [f"cam_{f}" for f in GEOM_FEATS],
    "geom_radar": [f"rad_{f}" for f in GEOM_FEATS],
    "geom_lidar": [f"lid_{f}" for f in GEOM_FEATS],
    "power": POW, "gps": ["gps_y", "gps_ok"],
    "pixel": [f"pix_{i}" for i in range(19)],
}
AVAIL = {"geom_cam": "cam_ok", "pixel": "cam_ok", "geom_radar": "rad_ok", "geom_lidar": "lid_ok", "gps": "gps_ok"}   # per-frame sensor-health -> availability mask
TEST_SPLITS = ("test_A", "test_B", "test_E", "test_Bp", "test_Ep", "test_w05", "test_w09", "test_out")
HO_SPLITS = ("test_A", "test_B", "test_w09", "test_out")
FULL = ["geom_fused", "geom_cam", "geom_radar", "geom_lidar", "power", "gps"]
CONFIGS = {   # name: (modalities, fusion, head)
    "power_gru (2018-style wireless-only)": (["power"], "concat", "gru"),
    "pixel_gru (black-box vision proxy)": (["pixel", "power", "gps"], "concat", "gru"),
    "geom_cam_gru": (["geom_cam", "power", "gps"], "concat", "gru"),
    "geom_radar_gru": (["geom_radar", "power", "gps"], "concat", "gru"),
    "geom_lidar_gru": (["geom_lidar", "power", "gps"], "concat", "gru"),
    "full_concat_gru": (FULL, "concat", "gru"),
    "full_gated_gru": (FULL, "gated", "gru"),
    "full_transformer_gru": (FULL, "transformer", "gru"),
    "full_transformer_cnnlstm": (FULL, "transformer", "cnn_lstm"),
    "full_transformer_ssm": (FULL, "transformer", "ssm"),
}


KEY = ("pixel_gru (black-box vision proxy)", "geom_cam_gru", "full_concat_gru", "full_gated_gru", "full_transformer_gru", "full_transformer_ssm")


def load_splits(cache_dir):
    return {s: [ensure_sequence(s, sd, c, w, o, cache_dir) for sd, c, w, o in specs] for s, specs in SPECS.items()}


def windows_all_frames(df, modalities, T=T):
    """Every frame k>=T-1 (no eligibility filter) -> used for per-frame risk series. Availability from the health columns."""
    from numpy.lib.stride_tricks import sliding_window_view
    n = len(df) - T + 1; av = _window_availability(df, modalities, AVAIL, T, None)
    xs = {m: sliding_window_view(df[cols].to_numpy(np.float32), T, axis=0).transpose(0, 2, 1) * av[:, :, j:j + 1] for j, (m, cols) in enumerate(modalities.items())}
    return {"x": xs, "y": np.full((n, 3), np.nan, np.float32), "avail": av, "names": list(modalities)}


def risk_series(model, df, modalities, drop=()):
    d = windows_all_frames(df, modalities)
    if drop: d = drop_modalities(d, drop)
    p = predict_proba(model, d); r = np.zeros(len(df)); r[T - 1:] = p.max(axis=1)
    r[df["blocked"].to_numpy() == 1] = 0.0       # link already down: nothing left to predict
    return r


def tune_threshold(val_dfs, risk_fn, cfg: HandoffConfig):
    best = (-1e9, 0.5)
    for thr in np.arange(0.1, 0.96, 0.05):
        c = HandoffConfig(**{**cfg.__dict__, "risk_threshold": float(thr)}); tot = 0.0
        for df in val_dfs:
            tot += simulate_handoff(df["t"].to_numpy(), risk_fn(df), df["blocked"].to_numpy(), c)["outage_reduction_s"]
        if tot > best[0]: best = (tot, float(thr))
    return best[1]


def evaluate_handoff(test_dfs, risk_fn, cfg: HandoffConfig, bootstrap=1000, seed=0):
    per = [simulate_handoff(df["t"].to_numpy(), risk_fn(df), df["blocked"].to_numpy(), cfg) for df in test_dfs]
    keys = ("n_events", "n_success", "n_late", "n_missed", "false_alarms", "reactive_outage_s", "proactive_outage_s")
    agg = {k: sum(r[k] for r in per) for k in keys}; agg["minutes"] = sum(len(df) for df in test_dfs) * 0.1 / 60.0
    agg["outage_reduction_pct"] = 100 * (agg["reactive_outage_s"] - agg["proactive_outage_s"]) / max(agg["reactive_outage_s"], 1e-9)
    agg["false_alarms_per_min"] = agg["false_alarms"] / max(agg["minutes"], 1e-9); agg["success_rate"] = agg["n_success"] / max(agg["n_events"], 1)
    rng = np.random.default_rng(seed); n = len(per); bs = []
    for _ in range(bootstrap):
        idx = rng.integers(0, n, n); rt = sum(per[i]["reactive_outage_s"] for i in idx); pt = sum(per[i]["proactive_outage_s"] for i in idx)
        bs.append(100 * (rt - pt) / max(rt, 1e-9))
    agg["reduction_ci95"] = [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
    return agg


def tune_threshold_budget(val_dfs, risk_fn, cfg: HandoffConfig, max_fa_per_min):
    """Lowest threshold whose false-alarm rate on VALIDATION is within budget -> (threshold, budget_met)."""
    minutes = sum(len(df) for df in val_dfs) * 0.1 / 60.0
    for thr in np.arange(0.05, 1.0, 0.01):
        c = HandoffConfig(**{**cfg.__dict__, "risk_threshold": float(thr)})
        fa = sum(simulate_handoff(df["t"].to_numpy(), risk_fn(df), df["blocked"].to_numpy(), c)["false_alarms"] for df in val_dfs)
        if fa / minutes <= max_fa_per_min: return float(thr), True
    return 1.0, False            # budget unattainable on validation: reported as such, never silently


def run(cache_dir="data/processed/synthetic", out_dir="results", artifacts="artifacts/models", epochs=20, seeds=(0, 1, 2), log=print):
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True); splits = load_splits(cache_dir); res = {"configs": {}, "notes": []}
    dfs = {s: [d for d, _ in v] for s, v in splits.items()}; cfg_h = HandoffConfig(); models = {}; t0 = time.time()
    for name, (mods, fusion, head) in CONFIGS.items():
        md = {m: MODS[m] for m in mods}; tr = build_arrays(dfs["train"], md, T, avail_cols=AVAIL); va = build_arrays(dfs["val"], md, T, avail_cols=AVAIL); runs = []
        for seed in (seeds if name in KEY else seeds[:1]):
            model = FusionTemporalModel({m: len(c) for m, c in md.items()}, fusion, head, d=48)
            tag = f"{name.split(' ')[0]}_s{seed}"; ck = Path(artifacts) / tag / "checkpoint.pt"; ck.parent.mkdir(parents=True, exist_ok=True)
            fit(model, tr, va, TrainConfig(epochs=epochs, seed=seed), ckpt_path=ck, log=None); export_model(model, Path(artifacts) / tag, md)
            models[(name, seed)] = model; row = {"seed": seed, "params": count_parameters(model)}
            for split in TEST_SPLITS:
                te = build_arrays(dfs[split], md, T, avail_cols=AVAIL); row[split] = horizon_metrics(te["y"], predict_proba(model, te))
            runs.append(row)
        res["configs"][name] = {"modalities": mods, "fusion": fusion, "head": head, "runs": runs}
        log(f"[{time.time() - t0:6.0f}s] {name}: AP(test_A,0.5s) per seed = {[round(r['test_A']['y_0.5'].get('ap', float('nan')), 3) for r in runs]}")
        atomic_write_json(res, out / "synthetic_benchmark.json")
    seed0 = seeds[0]; full_md = {m: MODS[m] for m in FULL}
    # ---- head latency
    lat = {}
    for head in ("gru", "cnn_lstm", "ssm"):
        m = FusionTemporalModel({k: len(v) for k, v in full_md.items()}, "transformer", head); x = {k: torch.zeros(1, T, len(v)) for k, v in full_md.items()}
        lat[head] = {"params": count_parameters(m), "latency_ms_batch1": inference_latency_ms(m, x, torch.ones(1, T, len(full_md)), 50)}
    res["latency"] = lat
    # ---- missing-modality (feature-level sensor loss at inference), mean over seeds where available
    mm = {}
    drops = {"none": [], "camera geometry": ["geom_cam"], "radar": ["geom_radar"], "lidar": ["geom_lidar"], "camera+lidar": ["geom_cam", "geom_lidar"],
             "all geometry (power+gps only)": ["geom_fused", "geom_cam", "geom_radar", "geom_lidar"]}
    te = build_arrays(dfs["test_A"], full_md, T, avail_cols=AVAIL)
    for name in ("full_concat_gru", "full_gated_gru", "full_transformer_gru", "full_transformer_ssm"):
        mm[name] = {}
        for dn, dl in drops.items():
            v = [horizon_metrics(te["y"], predict_proba(models[(name, sd)], drop_modalities(te, dl)))["y_0.5"].get("ap") for sd in seeds]
            mm[name][dn] = {"mean": float(np.mean(v)), "std": float(np.std(v)), "n": len(v)}
    res["missing_modality_ap_0.5s_test_A"] = mm
    # ---- handoff
    def mk(name, seed):
        md_ = {m: MODS[m] for m in CONFIGS[name][0]}; model = models[(name, seed)]; cache = {}
        def fn(df):
            key = id(df)
            if key not in cache: cache[key] = risk_series(model, df, md_)
            return cache[key]
        return fn
    risk_fns = {"reactive (never predicts)": lambda df: np.zeros(len(df)),
                "classical power-drop rule": lambda df: np.clip(df["pow_drop"].to_numpy() * 20 / 12.0, 0, 1),
                "geometry rule (raw MC prob, no learning)": lambda df: np.where(df["blocked"].to_numpy() == 1, 0.0, df["fus_p10"].to_numpy()),
                "oracle (upper bound)": lambda df: oracle_risk(df["t"].to_numpy(), df["blocked"].to_numpy(), 0.2)}
    for n in ("power_gru (2018-style wireless-only)", "pixel_gru (black-box vision proxy)", "geom_cam_gru", "full_concat_gru", "full_gated_gru", "full_transformer_gru", "full_transformer_ssm"):
        risk_fns[n] = mk(n, seed0)
    ho = {"cost_tuned": {}, "fa_budget": {}, "cost_sensitivity": {}}
    for name, fn in risk_fns.items():
        thr = 0.5 if name.startswith(("reactive", "oracle")) else tune_threshold(dfs["val"], fn, cfg_h)
        c = HandoffConfig(**{**cfg_h.__dict__, "risk_threshold": thr}); ho["cost_tuned"][name] = {"threshold": thr}
        for split in HO_SPLITS: ho["cost_tuned"][name][split] = evaluate_handoff(dfs[split], fn, c)
        if name.startswith("reactive"): continue
        ho["fa_budget"][name] = {}
        for budget in (2.0, 6.0):
            thr_b, met = (1.0, True) if name.startswith("oracle") else tune_threshold_budget(dfs["val"], fn, cfg_h, budget)
            cb = HandoffConfig(**{**cfg_h.__dict__, "risk_threshold": thr_b}); ho["fa_budget"][name][str(budget)] = {"threshold": thr_b, "met_on_val": met}
            for split in HO_SPLITS: ho["fa_budget"][name][str(budget)][split] = evaluate_handoff(dfs[split], fn, cb, bootstrap=300)
        if name in ("classical power-drop rule", "full_transformer_gru", "pixel_gru (black-box vision proxy)"):
            cx = HandoffConfig(**{**cfg_h.__dict__, "false_alarm_interruption_s": 0.06}); thr_x = tune_threshold(dfs["val"], fn, cx)
            ho["cost_sensitivity"][name] = {"false_alarm_interruption_s": 0.06, "threshold": thr_x,
                                            "test_A": evaluate_handoff(dfs["test_A"], fn, HandoffConfig(**{**cx.__dict__, "risk_threshold": thr_x}), bootstrap=300)}
        log(f"[{time.time() - t0:6.0f}s] handoff evaluated: {name}")
    res["handoff"] = ho; res["handoff_config"] = cfg_h.__dict__
    # ---- geometry accuracy: per true object, error of the BEST matching track + number of tracks (duplicates)
    geo = {}
    for split in ("test_A", "test_B", "test_E", "test_Bp", "test_Ep", "test_w05", "test_w09", "test_out"):
        geo[split] = {}
        for v in ("cam", "rad", "lid", "fus"):
            be = [e for _, d in splits[split] for e in d["best_err"][v]]; tp = [e for _, d in splits[split] for e in d["tracks_per_object"][v]]
            geo[split][v] = ({"median_m": float(np.median(be)), "p90_m": float(np.percentile(be, 90)), "tracks_per_object": float(np.mean(tp)), "n": len(be)}
                             if be else {"median_m": None, "p90_m": None, "tracks_per_object": None, "n": 0})
        lo = np.array([r for _, d in splits[split] for r in d["lidar_oracle"]])
        if len(lo): geo[split]["camera_vs_lidar_oracle"] = {"median_|cam-lidar|_m": float(np.median(lo[:, 1])), "median_|cam-truth|_m": float(np.median(lo[:, 2])), "n": int(len(lo))}
    res["geometry_accuracy"] = geo
    atomic_write_json(res, out / "synthetic_benchmark.json"); (out / "SYNTHETIC_BENCHMARK.md").write_text(to_markdown(res), encoding="utf-8")
    return res


def _ms(runs, split, horizon="y_0.5", key="ap"):
    v = [r[split][horizon].get(key) for r in runs if r[split][horizon].get(key) is not None]
    if not v: return "—"
    return f"{np.mean(v):.3f}" + (f" ± {np.std(v):.3f}" if len(v) > 1 else "")


def to_markdown(r):
    n_seeds = max(len(c["runs"]) for c in r["configs"].values())
    L = ["# Synthetic benchmark results (auto-generated)", "",
         "> **Synthetic data only.** These numbers validate the pipeline and the *relative* value of its parts under a controlled generator with exact "
         "ground truth. They are **not** DeepSense6G results and say nothing about real-world accuracy. The 'black-box vision proxy' uses pixel box "
         "features plus the same UE-position input as the geometry models - it is **not** a CNN on images and **not** a reproduction of Charan & Alkhateeb (2022).", "",
         f"Task: onset prediction (link currently clear) at 0.1 / 0.5 / 1.0 s. Metric: average precision (AP). Key configurations: mean ± std over {n_seeds} training seeds "
         "(B and E use different scenes from A: compare camera-only vs radar/LiDAR across those splits to separate scene difficulty from mounting; the paired columns hold the scenes fixed. Test set is only 6 sequences / ~48 events per split, so differences below ~0.03 AP should not be read as real).", "",
         "## 1. Prediction quality (AP)", "", "| Config | params | A 0.5s | A 1.0s | B (other scenes) | E (other scenes) | **B paired** | **E paired** | weather 0.5 | weather 0.9 | sensor outages |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for n, c in r["configs"].items():
        ru = c["runs"]; L.append(f"| {n} | {ru[0]['params']} | {_ms(ru,'test_A')} | {_ms(ru,'test_A','y_1')} | {_ms(ru,'test_B')} | {_ms(ru,'test_E')} | {_ms(ru,'test_Bp')} | {_ms(ru,'test_Ep')} | {_ms(ru,'test_w05')} | {_ms(ru,'test_w09')} | {_ms(ru,'test_out')} |")
    L += ["", "## 2. Heads (same transformer fusion, same input)", "", "| Head | params | latency ms (batch 1, CPU) |", "|---|---|---|"]
    for h, v in r["latency"].items(): L.append(f"| {h} | {v['params']} | {v['latency_ms_batch1']:.1f} |")
    mm = r["missing_modality_ap_0.5s_test_A"]; cols = list(next(iter(mm.values())).keys())
    L += ["", "## 3. Missing-modality robustness (AP @0.5 s, test_A; feature groups removed at inference)", "", "| Model | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
    for n, row in mm.items(): L.append(f"| {n} | " + " | ".join(f"{row[c]['mean']:.3f} ± {row[c]['std']:.3f}" for c in cols) + " |")
    ho = r["handoff"]; hc = r["handoff_config"]
    L += ["", "## 4. Handoff outage - cost-tuned threshold (validation-tuned)", "",
          f"Reactive recovery = {hc['reactive_detect_delay_s']*1000:.0f} ms detect + {hc['switch_delay_s']*1000:.0f} ms switch; false alarm = {hc['false_alarm_interruption_s']*1000:.0f} ms. "
          "Because a false alarm is cheap relative to a missed event, **this metric saturates (~85-95 %) for any predictor with high recall and cannot rank methods**; use section 5.", "",
          "| Strategy | split | events | success | missed | false alarms | reduction % [95% CI over sequences] |", "|---|---|---|---|---|---|---|"]
    for n, v in ho["cost_tuned"].items():
        for s_ in HO_SPLITS:
            h = v[s_]; L.append(f"| {n} | {s_} | {h['n_events']} | {h['n_success']} | {h['n_missed']} | {h['false_alarms']} | {h['outage_reduction_pct']:.1f} [{h['reduction_ci95'][0]:.1f}, {h['reduction_ci95'][1]:.1f}] |")
    L += ["", "## 5. Handoff operating points - success rate at a fixed false-alarm budget (threshold chosen on validation)", "",
          "Success = handoff completed before the link dropped. Thresholds are tuned on only 5 validation sequences, so the *realised* false-alarm rate on test can differ "
          "from the budget; compare strategies at their realised FA/min. ⚠ = budget unattainable on validation (fallback threshold 1.0) or test FA/min > 2x budget.", "",
          "| Strategy | budget FA/min | split | success rate | FA/min (test) | outage reduction % | |", "|---|---|---|---|---|---|---|"]
    for n, byb in ho["fa_budget"].items():
        for b, v in byb.items():
            for s_ in HO_SPLITS:
                h = v[s_]; flag = "⚠" if (not v.get("met_on_val", True) or h["false_alarms_per_min"] > 2 * float(b)) else ""
                L.append(f"| {n} | {b} | {s_} | {h['success_rate']:.2f} | {h['false_alarms_per_min']:.1f} | {h['outage_reduction_pct']:.1f} | {flag} |")
    if ho.get("cost_sensitivity"):
        L += ["", "## 6. Sensitivity to the cost of a false alarm (60 ms instead of 10 ms, threshold re-tuned)", "", "| Strategy | success | missed | false alarms | reduction % [CI] |", "|---|---|---|---|---|"]
        for n, v in ho["cost_sensitivity"].items():
            h = v["test_A"]; L.append(f"| {n} | {h['n_success']}/{h['n_events']} | {h['n_missed']} | {h['false_alarms']} | {h['outage_reduction_pct']:.1f} [{h['reduction_ci95'][0]:.1f}, {h['reduction_ci95'][1]:.1f}] |")
    L += ["", "## 7. World-frame position error vs exact ground truth: BEST matching track per true object (median m, p90) and tracks per object (1.0 = no duplicates)", "",
          "| Split | camera | radar | lidar | fused |", "|---|---|---|---|---|"]
    for s_, v in r["geometry_accuracy"].items():
        cell = lambda k: "no tracks / sensor down" if v[k]["median_m"] is None else f"{v[k]['median_m']:.3f} (p90 {v[k]['p90_m']:.2f}) · {v[k]['tracks_per_object']:.2f}/obj"
        L.append(f"| {s_} | " + " | ".join(cell(k) for k in ("cam", "rad", "lid", "fus")) + " |")
    return "\n".join(L) + "\n"
