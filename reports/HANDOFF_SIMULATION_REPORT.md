# Proactive Handoff Simulation Report

**Module Path:** [handoff.py](../src/geosense/decision/handoff.py) | **Evaluation Script:** [run_advanced_fusion_and_optuna.py](../scripts/run_advanced_fusion_and_optuna.py)  
**Validation Note:** *All outage reductions reflect event-level discrete-time simulation on held-out real DeepSense 6G blockage recordings (`517` test events across `138.77` min in `s21 + s24`, reactive outage baseline `= 77.472 s`, `switch_delay = 0.05 s`, `reactive_detect_delay = 0.10 s`, `false_alarm_interruption = 0.01 s`, `cooldown = 0.5 s`, `validity_window = 1.5 s`), NOT live over-the-air network measurements.*

---

## 1. Handoff Policy Comparison (Thresholds Tuned Strictly on Validation `s20 + s28`)

| Strategy | Val Thr | Success / 517 | Late | Missed | Triggers | False Alarms (`FA/min`) | Proactive Outage (s) | Outage Reduction |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `reactive_baseline` | `0.50` | `0` (`0.00%`) | `0` | `517` | `0` | `0` (`0.00/min`) | `77.472` | `0.00%` |
| `power_threshold_rule` | `0.75` | `168` (`32.50%`) | `335` | `14` | `1,379` | `876` (`6.31/min`) | `29.210` | `62.30%` |
| `champion_fixed_0.50` | `0.50` | **`449` (`86.85%`)** | `0` | **`68`** | `931` | `482` (`3.47/min`) | `15.020` | `80.61%` |
| **`champion_cost_tuned`** | `0.65` | `442` (`85.49%`) | `0` | `75` | `778` | `336` (`2.42/min`) | **`14.610`** | **`81.14%`** |
| **`champion_reliability_hysteresis`** | `0.50` | `435` (`84.14%`) | `0` | `82` | `763` | **`328` (`2.36/min`)** | `15.541` | `79.94%` |
| `oracle_upper_bound` | `0.50` | `515` (`99.61%`) | `0` | `2` | `515` | `0` (`0.00/min`) | `0.300` | `99.61%` |

---

## 2. Operational Analysis

1. **Zero Late Triggers vs RF Heuristic:** The RF `power_threshold_rule` triggers **after or at fade onset** (`335` late events out of `517`) and incurs `6.31 FA/min`, whereas the multimodal Optuna Champion achieves **`0` late events** across all three operating points.
2. **Cost-Tuned vs Reliability-Aware Hysteresis Trade-off:** Cost tuning on validation cuts total simulated outage from `77.472 s` down to **`14.610 s` (`81.14%` reduction)** at `2.42 FA/min`; applying causal EMA + `2`-step confirmation (`reliability_aware_risk`) lowers false alarms further to **`2.36 FA/min`** (`79.94%` outage reduction).
