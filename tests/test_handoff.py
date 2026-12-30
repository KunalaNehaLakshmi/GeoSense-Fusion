import numpy as np
from geosense.decision.handoff import HandoffConfig, HandoffDecisionLayer, blockage_events, oracle_risk, simulate_handoff


def _scene(n=100, a=40, b=60):
    t = np.arange(n) * 0.1; return t, np.array([a <= i < b for i in range(n)])


def test_never_predicting_gives_zero_reduction():
    # regression test for the v3 bug (never-predict was credited ~92%)
    t, blk = _scene(); r = simulate_handoff(t, np.zeros(len(t)), blk)
    assert r["outage_reduction_s"] == 0.0 and r["n_missed"] == 1 and r["false_alarms"] == 0


def test_oracle_is_upper_bound_and_perfect():
    t, blk = _scene(); r = simulate_handoff(t, oracle_risk(t, blk, 0.2), blk)
    assert r["n_success"] == 1 and r["proactive_outage_s"] == 0.0 and r["outage_reduction_pct"] == 100.0


def test_always_trigger_is_penalised_by_false_alarms():
    t, blk = _scene(); r = simulate_handoff(t, np.ones(len(t)), blk)
    assert r["false_alarms"] >= 15 and r["outage_reduction_s"] < 0.05


def test_late_trigger_partial_benefit():
    t, blk = _scene(); risk = np.zeros(len(t)); risk[39] = 1.0           # fires 0.1 s before onset
    r = simulate_handoff(t, risk, blk, HandoffConfig(switch_delay_s=0.2))   # needs 0.2 s -> completes 0.1 s after onset
    assert r["n_late"] == 1 and abs(r["events"][0]["proactive_outage_s"] - 0.1) < 1e-9


def test_trigger_after_event_ends_is_false_alarm():
    t, blk = _scene(); risk = np.zeros(len(t)); risk[90] = 1.0
    r = simulate_handoff(t, risk, blk)
    assert r["false_alarms"] == 1 and r["n_missed"] == 1


def test_censored_event_at_start_not_credited():
    t = np.arange(50) * 0.1; blk = np.array([i < 10 for i in range(50)]); r = simulate_handoff(t, np.ones(50), blk)
    assert r["events"][0]["outcome"] == "censored"


def test_decision_layer_threshold_and_cooldown():
    layer = HandoffDecisionLayer(HandoffConfig(risk_threshold=0.7, cooldown_s=1.0))
    assert layer.decide(0.6, 0.0)["handoff"] is False
    assert layer.decide(0.9, 0.1)["handoff"] is True
    assert layer.decide(0.95, 0.5)["handoff"] is False                    # cooldown
    assert layer.decide(0.95, 1.2)["handoff"] is True
    assert layer.decide(0.95, 5.0, candidate_available=False)["handoff"] is False


def test_events_extraction():
    assert blockage_events(None, [0, 1, 1, 0, 1]) == [(1, 2), (4, 4)]


def test_fa_budget_reports_unattainable_budget_instead_of_hiding_it():
    from geosense.experiments.benchmark import tune_threshold_budget
    import pandas as pd
    n = 300; t = np.arange(n) * 0.1; blk = np.zeros(n, bool); blk[250:260] = True
    df = pd.DataFrame({"t": t, "blocked": blk.astype(int)})
    always = lambda d: np.ones(len(d))                                   # fires constantly -> budget of 1 FA/min impossible
    thr, met = tune_threshold_budget([df], always, HandoffConfig(), 1.0)
    assert met is False and thr == 1.0
    sparse = lambda d: np.where(np.arange(len(d)) == 245, 1.0, 0.0)       # one well-timed trigger
    thr, met = tune_threshold_budget([df], sparse, HandoffConfig(), 1.0)
    assert met is True and thr <= 1.0
