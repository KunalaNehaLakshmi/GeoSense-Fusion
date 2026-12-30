"""Proactive-handoff decision layer and an event-level outage simulator.

Why v3's simulator was invalid: when no handoff fired it charged only the (tiny) handoff cost instead of
the reactive outage, so a system that NEVER predicted anything was credited with a ~92% reduction.
Here every blockage event is evaluated explicitly and the reactive mechanism is always the fallback:

  reactive outage      = min(event_duration, detect_delay + switch_delay)
  proactive, trigger at t_trig attributed to the event (within `validity_window_s` before / during it):
      completion = t_trig + switch_delay
      outage     = min(reactive_outage, duration, max(0, completion - onset) if t_trig < onset
                                                  else (t_trig - onset) + switch_delay)
  no attributed trigger -> outage = reactive outage
  every trigger that is not attributed to a real event is a FALSE ALARM costing `false_alarm_interruption_s`.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np


@dataclass
class HandoffConfig:
    risk_threshold: float = 0.5
    switch_delay_s: float = 0.05
    reactive_detect_delay_s: float = 0.10
    false_alarm_interruption_s: float = 0.01
    cooldown_s: float = 0.5
    validity_window_s: float = 1.5

    @property
    def reactive_recovery_s(self): return self.reactive_detect_delay_s + self.switch_delay_s


class HandoffDecisionLayer:
    """Stateful trigger: fire when risk >= threshold, a candidate exists, and the cooldown has elapsed."""
    def __init__(self, config: HandoffConfig | None = None):
        self.config = config or HandoffConfig(); self.last_handoff = -1e18

    def decide(self, risk, now_s, candidate_available=True):
        c = self.config
        trig = (risk is not None and float(risk) >= c.risk_threshold and candidate_available
                and (now_s - self.last_handoff) >= c.cooldown_s)
        if trig:
            self.last_handoff = now_s
        return {"handoff": bool(trig), "reason": "predicted_blockage" if trig else "hold",
                "risk": None if risk is None else float(risk)}


def blockage_events(times, blocked):
    """List of (onset_index, last_blocked_index) for contiguous blocked runs."""
    b = np.asarray(blocked).astype(bool); ev = []; i = 0; n = len(b)
    while i < n:
        if b[i]:
            j = i
            while j + 1 < n and b[j + 1]: j += 1
            ev.append((i, j)); i = j + 1
        else:
            i += 1
    return ev


def simulate_handoff(times, risk, blocked, config: HandoffConfig | None = None, candidate_available=None):
    cfg = config or HandoffConfig()
    t = np.asarray(times, float); r = np.asarray(risk, float); b = np.asarray(blocked).astype(bool)
    if not (len(t) == len(r) == len(b)):
        raise ValueError("times, risk and blocked must have equal length")
    if len(t) > 1 and not np.all(np.diff(t) > 0):
        raise ValueError("times must be strictly increasing")
    dt = float(np.median(np.diff(t))) if len(t) > 1 else 0.0
    cand = np.ones(len(t), bool) if candidate_available is None else np.asarray(candidate_available, bool)
    layer = HandoffDecisionLayer(cfg)
    triggers = [float(t[k]) for k in range(len(t)) if layer.decide(np.nan_to_num(r[k], nan=0.0), t[k], cand[k])["handoff"]]
    used = set(); res = []; reactive_total = 0.0; proactive_total = 0.0
    for (i0, i1) in blockage_events(t, b):
        onset = float(t[i0]); duration = float(t[i1] - t[i0] + dt)
        react = min(duration, cfg.reactive_recovery_s)
        censored = (i0 == 0)                       # blocked from the first sample: nothing could be predicted
        trig = None
        if not censored:
            for k, tt in enumerate(triggers):
                if k in used: continue
                if onset - cfg.validity_window_s <= tt <= float(t[i1]):
                    trig = k; break
        if trig is None:
            out, kind, lead = react, ("censored" if censored else "missed"), None
        else:
            used.add(trig); tt = triggers[trig]
            raw = max(0.0, tt + cfg.switch_delay_s - onset) if tt < onset else (tt - onset) + cfg.switch_delay_s
            out = min(react, duration, raw)
            kind = "success" if out == 0.0 else "late"
            lead = onset - tt
        reactive_total += react; proactive_total += out
        res.append({"onset_s": onset, "duration_s": duration, "reactive_outage_s": react, "proactive_outage_s": out,
                    "outcome": kind, "lead_time_s": lead})
    false_alarms = len(triggers) - len(used)
    proactive_total += false_alarms * cfg.false_alarm_interruption_s
    red = reactive_total - proactive_total
    n_ev = len(res)
    return {"n_events": n_ev, "n_success": sum(e["outcome"] == "success" for e in res),
            "n_late": sum(e["outcome"] == "late" for e in res), "n_missed": sum(e["outcome"] == "missed" for e in res),
            "n_censored": sum(e["outcome"] == "censored" for e in res), "n_triggers": len(triggers),
            "false_alarms": int(false_alarms), "reactive_outage_s": float(reactive_total),
            "proactive_outage_s": float(proactive_total), "outage_reduction_s": float(red),
            "outage_reduction_pct": float(100 * red / reactive_total) if reactive_total > 0 else 0.0,
            "mean_lead_time_s": float(np.mean([e["lead_time_s"] for e in res if e["lead_time_s"] is not None]))
            if any(e["lead_time_s"] is not None for e in res) else None, "events": res}


def oracle_risk(times, blocked, lead_s=0.2):
    """Perfect predictor: risk=1 on the `lead_s` seconds before each onset (upper bound for sanity checks)."""
    t = np.asarray(times, float); r = np.zeros(len(t))
    for i0, _ in blockage_events(t, blocked):
        r[(t >= t[i0] - lead_s) & (t < t[i0])] = 1.0
    return r


def reliability_aware_risk(probs: np.ndarray, reliability: np.ndarray | None = None, ema_alpha: float = 0.65, confirm_steps: int = 2, enter_thr: float = 0.40) -> np.ndarray:
    """Apply causal EMA hysteresis & sensor-reliability scaling for fewer false handoffs."""
    p = np.asarray(probs, dtype=float)
    if reliability is not None:
        rel = np.clip(np.asarray(reliability, dtype=float), 0.25, 1.0)
        p = p * rel
    n = len(p)
    out = np.zeros(n, dtype=float)
    ema = 0.0
    streak = 0
    for i in range(n):
        ema = p[i] if i == 0 else (ema_alpha * p[i] + (1.0 - ema_alpha) * ema)
        if ema >= enter_thr:
            streak += 1
        else:
            streak = max(0, streak - 1)
        out[i] = ema if streak >= confirm_steps else min(ema, enter_thr * 0.5)
    return out
