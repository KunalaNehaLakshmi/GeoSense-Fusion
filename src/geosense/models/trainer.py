"""Window building, training (resumable), Platt calibration, prediction and export for FusionTemporalModel."""
from __future__ import annotations
import copy, io, json
from dataclasses import dataclass, asdict
from pathlib import Path
import numpy as np
import torch
from numpy.lib.stride_tricks import sliding_window_view
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from ..checkpointing import atomic_write_bytes, atomic_write_json, fingerprint

HORIZON_COLS = ("y_0.1", "y_0.5", "y_1")


# ------------------------------------------------------------------ data
def _window_availability(df, modalities, avail_cols, T, end):
    """(n_windows, T, M) availability from per-frame sensor-health columns (1 where a modality has no health column)."""
    from numpy.lib.stride_tricks import sliding_window_view
    cols = []
    for m in modalities:
        c = (avail_cols or {}).get(m)
        cols.append(sliding_window_view(df[c].to_numpy(np.float32), T).astype(np.float32) if c else np.ones((len(df) - T + 1, T), np.float32))
    return np.stack(cols, axis=2)


def build_arrays(seq_dfs, modalities: dict, T=10, label_cols=HORIZON_COLS, avail_cols=None):
    """Sliding windows per sequence (never across sequences). Only rows whose link is NOT already blocked
    (the onset-prediction task) and that have at least one known future label are kept.
    avail_cols: {modality: per-frame 0/1 sensor-health column}; unavailable steps are zeroed and masked."""
    xs = {m: [] for m in modalities}; ys = []; meta = []; avs = []
    for df in seq_dfs:
        n = len(df)
        if n < T: continue
        end = np.arange(T - 1, n)
        y = df[list(label_cols)].to_numpy(np.float32)[end]; blocked_now = df["blocked"].to_numpy()[end]
        keep = (blocked_now == 0) & ~np.isnan(y).all(axis=1)
        av = _window_availability(df, modalities, avail_cols, T, end)
        for j, (m, cols) in enumerate(modalities.items()):
            arr = df[cols].to_numpy(np.float32)
            w = sliding_window_view(arr, T, axis=0).transpose(0, 2, 1) * av[:, :, j:j + 1]      # zero what is unavailable
            xs[m].append(w[keep])
        avs.append(av[keep]); ys.append(y[keep]); meta.append(np.c_[df["seq"].to_numpy()[end][keep], end[keep], blocked_now[keep]])
    if not ys:
        raise ValueError("No windows could be built")
    return {"x": {m: np.concatenate(v) for m, v in xs.items()}, "y": np.concatenate(ys), "meta": np.concatenate(meta),
            "avail": np.concatenate(avs), "names": list(modalities)}


def drop_modalities(data, drop):
    """Return a copy with the named modalities removed (zero features, availability 0) - test-time sensor failure."""
    out = {"x": {k: v.copy() for k, v in data["x"].items()}, "y": data["y"], "meta": data["meta"],
           "avail": data["avail"].copy(), "names": data["names"]}
    for m in drop:
        out["x"][m][:] = 0.0; out["avail"][:, :, out["names"].index(m)] = 0.0
    return out


# ------------------------------------------------------------------ metrics
def ece(y, p, bins=10):
    y = np.asarray(y); p = np.asarray(p); e = 0.0; edges = np.linspace(0, 1, bins + 1)
    for a, b in zip(edges[:-1], edges[1:]):
        m = (p >= a) & (p < b if b < 1 else p <= b)
        if m.any(): e += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(e)


def horizon_metrics(y, p, thresholds=None, label_cols=HORIZON_COLS):
    from sklearn.metrics import roc_auc_score, precision_recall_fscore_support
    out = {}
    for h, name in enumerate(label_cols):
        m = ~np.isnan(y[:, h]); yy, pp = y[m, h].astype(int), p[m, h]
        if len(np.unique(yy)) < 2:
            out[name] = {"n": int(m.sum()), "pos": int(yy.sum())}; continue
        thr = 0.5 if thresholds is None else thresholds[h]
        pr, rc, f1, _ = precision_recall_fscore_support(yy, (pp >= thr).astype(int), average="binary", zero_division=0)
        out[name] = {"n": int(m.sum()), "pos": int(yy.sum()), "ap": float(average_precision_score(yy, pp)),
                     "auroc": float(roc_auc_score(yy, pp)), "precision": float(pr), "recall": float(rc), "f1": float(f1),
                     "ece": ece(yy, pp)}
    return out


# ------------------------------------------------------------------ training
@dataclass
class TrainConfig:
    epochs: int = 25; batch_size: int = 128; lr: float = 2e-3; weight_decay: float = 1e-4; patience: int = 6
    modality_dropout: float = 0.25; clip: float = 1.0; seed: int = 0; use_amp: bool = False
    use_scheduler: bool = False; min_lr: float = 1e-5; focal_gamma: float = 0.0


def _cpu_tensors(data):
    x = {k: torch.as_tensor(v, dtype=torch.float32) for k, v in data["x"].items()}
    return x, torch.as_tensor(data["avail"], dtype=torch.float32), torch.as_tensor(data["y"], dtype=torch.float32)


def _masked_bce(logits, y, pos_weight, focal_gamma: float = 0.0):
    m = ~torch.isnan(y); yy = torch.nan_to_num(y)
    loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, yy, pos_weight=pos_weight, reduction="none")
    if focal_gamma > 0.0:
        p = torch.sigmoid(logits.detach())
        pt = torch.where(yy > 0.5, p, 1.0 - p)
        loss = loss * ((1.0 - pt).clamp(min=1e-4) ** focal_gamma)
    return (loss * m).sum() / m.sum().clamp(min=1)


@torch.no_grad()
def predict_logits(model, data, batch_size=512, device="cpu"):
    model.eval()
    dev = torch.device(device)
    model.to(dev)
    x, a, _ = _cpu_tensors(data)
    out = []
    for i in range(0, len(a), batch_size):
        xb = {k: v[i:i + batch_size].to(dev, non_blocking=True) for k, v in x.items()}
        ab = a[i:i + batch_size].to(dev, non_blocking=True)
        out.append(model(xb, ab).float().cpu().numpy())
    return np.concatenate(out)


def predict_proba(model, data, device="cpu", batch_size=512):
    z = predict_logits(model, data, batch_size=batch_size, device=device)
    cal = getattr(model, "calibration", None)
    if cal is not None: z = z * np.asarray(cal["a"]) + np.asarray(cal["b"])
    z = np.clip(z, -40.0, 40.0)
    return 1 / (1 + np.exp(-z))


def fit_platt(model, val, device="cpu", batch_size=512):
    z = predict_logits(model, val, batch_size=batch_size, device=device); a, b = [], []
    for h in range(z.shape[1]):
        m = ~np.isnan(val["y"][:, h])
        if len(np.unique(val["y"][m, h])) < 2: a.append(1.0); b.append(0.0); continue
        lr = LogisticRegression(C=1e4).fit(z[m, h:h + 1], val["y"][m, h].astype(int)); a.append(float(lr.coef_[0, 0])); b.append(float(lr.intercept_[0]))
    model.calibration = {"a": a, "b": b}


def fit(model, train, val, cfg: TrainConfig | None = None, ckpt_path=None, device="cpu", log=None):
    cfg = cfg or TrainConfig(); torch.manual_seed(cfg.seed); rng = np.random.default_rng(cfg.seed)
    dev = torch.device(device)
    model.to(dev); xt, at, yt = _cpu_tensors(train); n = len(at); M = at.shape[2]
    y = train["y"]; pw = []
    for h in range(y.shape[1]):
        m = ~np.isnan(y[:, h]); pos = max(float(y[m, h].sum()), 1.0); pw.append(float(np.clip((m.sum() - pos) / pos, 1.0, 20.0)))
    pos_weight = torch.tensor(pw, device=dev, dtype=torch.float32)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(cfg.epochs, 1), eta_min=cfg.min_lr) if cfg.use_scheduler else None
    amp_enabled = bool(cfg.use_amp and dev.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)
    fp = fingerprint({"cfg": asdict(cfg), "model": [model.fusion_name, model.head_name, model.names], "n": n})
    state = {"epoch": 0, "best": -1.0, "best_state": None, "bad": 0, "history": []}
    loaded_cal = None
    if ckpt_path and Path(ckpt_path).exists():
        ck = torch.load(Path(ckpt_path), map_location=dev, weights_only=False)
        if ck.get("fingerprint") == fp:
            model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); state = ck["state"]
            loaded_cal = ck.get("calibration")
            if sched is not None and ck.get("sched") is not None:
                sched.load_state_dict(ck["sched"])
    start_ep = state["epoch"] if (state["bad"] < cfg.patience and state["epoch"] < cfg.epochs) else cfg.epochs
    for epoch in range(start_ep, cfg.epochs):     # a finished (early-stopped / completed) checkpoint is not trained further
        model.train(); perm = rng.permutation(n)
        loss_sum = 0.0; n_batches = 0
        for i in range(0, n, cfg.batch_size):
            idx = torch.as_tensor(perm[i:i + cfg.batch_size], dtype=torch.long)
            xb = {k: v[idx].to(dev, non_blocking=True) for k, v in xt.items()}
            ab = at[idx].to(dev, non_blocking=True).clone()
            yb = yt[idx].to(dev, non_blocking=True)
            if cfg.modality_dropout > 0 and M > 1:                       # train-time sensor failure -> graceful degradation
                drop = torch.as_tensor(rng.random((len(idx), M)) < cfg.modality_dropout, device=dev)
                drop[drop.all(dim=1)] = False
                ab = ab * (~drop).float().unsqueeze(1)
                for j, name in enumerate(model.names): xb[name] = xb[name] * ab[:, :, j:j + 1]
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=amp_enabled):
                loss = _masked_bce(model(xb, ab), yb, pos_weight, focal_gamma=cfg.focal_gamma)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.clip)
            scaler.step(opt)
            scaler.update()
            loss_sum += float(loss.detach()); n_batches += 1
        if sched is not None:
            sched.step()
        p_logits = predict_logits(model, val, batch_size=max(cfg.batch_size * 2, 512), device=dev)
        p = 1 / (1 + np.exp(-np.clip(p_logits, -40.0, 40.0))); aps = []
        for h in range(p.shape[1]):
            m = ~np.isnan(val["y"][:, h])
            if len(np.unique(val["y"][m, h])) > 1: aps.append(average_precision_score(val["y"][m, h], p[m, h]))
        score = float(np.mean(aps)) if aps else 0.0
        state["history"].append({"epoch": epoch + 1, "train_loss": loss_sum / max(n_batches, 1), "val_ap": score, "lr": float(opt.param_groups[0]["lr"])})
        if score > state["best"]: state.update(best=score, best_state={k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, bad=0)
        else: state["bad"] += 1
        state["epoch"] = epoch + 1
        if log: log(f"  epoch {epoch + 1:02d} loss={loss_sum / max(n_batches, 1):.4f} val_ap={score:.3f} best={state['best']:.3f}")
        if ckpt_path:
            buf = io.BytesIO(); torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": (sched.state_dict() if sched is not None else None), "state": state, "fingerprint": fp}, buf)
            atomic_write_bytes(buf.getvalue(), ckpt_path)
        if state["bad"] >= cfg.patience: break
    if state["best_state"] is not None: model.load_state_dict(state["best_state"])
    if start_ep >= cfg.epochs and loaded_cal is not None:
        model.calibration = loaded_cal
    else:
        fit_platt(model, val, device=dev)
        if ckpt_path:
            buf = io.BytesIO()
            torch.save({
                "model": model.state_dict(),
                "best_model": model.state_dict(),
                "opt": opt.state_dict(),
                "sched": (sched.state_dict() if sched is not None else None),
                "state": state,
                "calibration": getattr(model, "calibration", None),
                "fingerprint": fp,
            }, buf)
            atomic_write_bytes(buf.getvalue(), ckpt_path)
    return state["history"]


def load_checkpoint_into_model(model, ckpt_path, map_location="cpu"):
    """Load best_model / state['best_state'] and persisted Platt calibration from a Phase 22+ or legacy checkpoint."""
    ck = torch.load(Path(ckpt_path), map_location=map_location, weights_only=False)
    state_dict = ck.get("best_model")
    if state_dict is None and isinstance(ck.get("state"), dict):
        state_dict = ck["state"].get("best_state")
    if state_dict is None:
        state_dict = ck.get("model", ck)
    model.load_state_dict(state_dict)
    if ck.get("calibration") is not None:
        model.calibration = ck["calibration"]
    return ck


def export_model(model, directory, modalities, extra=None, T=10):
    """Write state_dict + architecture/modality spec + calibration; try a TorchScript trace as a deployable artifact."""
    d = Path(directory); d.mkdir(parents=True, exist_ok=True)
    spec = {"fusion": model.fusion_name, "head": model.head_name, "modalities": modalities, "names": model.names,
            "calibration": getattr(model, "calibration", None), **(extra or {})}
    buf = io.BytesIO(); torch.save(model.state_dict(), buf); atomic_write_bytes(buf.getvalue(), d / "model_state.pt")
    atomic_write_json(spec, d / "model_spec.json")
    try:
        model.eval().cpu()
        ex_x = {n: torch.zeros(1, T, len(modalities[n])) for n in model.names}; ex_a = torch.ones(1, T, len(model.names))
        traced = torch.jit.trace(model, (ex_x, ex_a), strict=False); traced.save(str(d / "model_traced.pt")); spec["torchscript"] = True
    except Exception as e:      # tracing is best-effort
        spec["torchscript"] = f"failed: {type(e).__name__}"
    atomic_write_json(spec, d / "model_spec.json"); return d
