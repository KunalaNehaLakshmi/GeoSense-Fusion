# Phase 26 Calibration & Class-Imbalance Engineering Report (`PHASE26_CALIBRATION_AND_IMBALANCE_REPORT.md`)

**Sources:** `../src/geosense/evaluation/blockage_metrics.py`, `../results/real_data/phase26/phase9_to_12/phase9_to_12_results.json`, and `PHASE26_EVENT_LEVEL_EVALUATION.csv`.

---

## 1. Horizon Imbalance & Accuracy Illusion

Across `MM6` (`58,403` Test `y_1` samples) and `Locked [18, 29]` (`213,777` `y_1` samples), blockage frames remain heavily minority-class:
- **MM6 Val `[20, 28]`:** `y_0.5 = 2.71%`, `y_1 = 6.06%`, `y_2 = 11.88%`.
- **MM6 Test `[21, 24]`:** `y_0.5 = 2.45%`, `y_1 = 5.40%`, `y_2 = 10.70%`.
- **Locked `[18, 29]`:** `y_0.5 = 2.85%`, `y_1 = 6.15%`, `y_2 = 11.96%`.

An always-`"no"` predictor achieves `88.0–97.6%` ordinary accuracy, confirming that **PR-AUC, calibrated ECE, F1, lead-time event recall, and FA/min-bounded handoff outage reduction** must govern model selection.

---

## 2. Controlled Loss, Temporal Smoothing & Platt Calibration Comparison (`7_geom_multi_obj_fusion`, `T = 27`)

Six objectives were compared under identical `T=27` trajectories (`phase9_to_12_results.json`):

| Loss Configuration | Val `y_0.5` | Val `y_1` | Val `y_2` | Val ECE Pre -> Post Platt | Test `y_1` | Test `y_0.5 / y_2` | Test `y_1` F1 | Test OutRed (Sim) |
|---|---:|---:|---:|---|---:|---|---|---:|
| `p10_bce_unweighted` | 0.5920 | 0.6027 | 0.4608 | `0.0062 -> 0.0054` | 0.6976 | `0.7698 / 0.5064` | **0.7299** | 80.68% @ 3.01 FA/min |
| `p10_wbce_cap4` | **0.7002** | 0.6205 | 0.4618 | `0.0276 -> 0.0061` | **0.7086** | **`0.7928`** / `0.5257` | 0.7224 | **81.39%** @ 2.72 FA/min |
| `p10_wbce_cap8` | 0.6092 | 0.5953 | 0.4575 | `0.1181 -> 0.0063` | 0.6887 | `0.7726 / 0.5190` | 0.7027 | 78.96% @ 3.32 FA/min |
| `p10_wbce_cap8_tol1` (target smoothing) | 0.6043 | 0.5912 | 0.4574 | `0.1207 -> 0.0068` | 0.6900 | `0.7709 / 0.5223` | 0.7061 | 78.84% @ 3.60 FA/min |
| **`p10_focal_g1.5` (Val Winner)** | 0.6593 | **0.6305** | **0.4698** | `0.2552 -> 0.0084` | 0.7023 | `0.7869` / **`0.5308`** | 0.7238 | 81.06% @ 2.90 FA/min |
| `p10_asymmetric` | 0.5839 | 0.5763 | 0.4512 | `0.3734 -> 0.0107` | 0.6906 | `0.7647 / 0.5180` | 0.7153 | 80.32% @ 3.53 FA/min |

### Findings
1. **Unweighted BCE is natively calibrated (`ECE = 0.0062`)**, whereas focal (`0.2552`) and asymmetric (`0.3734`) losses distort raw logit probabilities; **Val-fit Platt scaling (`fit_platt`) restores `ECE <= 0.0107`** across every objective (`Test ECE = 0.0047–0.0149`).
2. **`p10_focal_g1.5` (`tol=False`) won Validation `y_1 = 0.6305`** (`Test y_2 = 0.5308`), while moderated positive weighting (`wbce_cap4`) achieved strongest `Test y_1 = 0.7086` (`y_0.5 = 0.7928`). Higher weights (`cap8 = 0.5953`) or soft `±1`-frame label smoothing (`tol1 = 0.5912`) did not help over crisp labels (`tol=False`).

---

## 3. Dwell-Time Hysteresis Sweep (`k_dwell = 1, 2, 3` Consecutive Frames)

Evaluated on Val (`1,101` events, `306.99 min`) and Test (`517` events, `138.77 min`):

| Split | `k_dwell` | False Alarms | FA / min | Detection Rate | Sim Outage Reduction |
|---|---:|---:|---:|---:|---:|
| Val | `k = 1` | 1,156 | 3.766 | **83.92%** | **76.91%** |
| Val | `k = 2` | 791 | 2.577 (-31.6%) | 81.20% | 76.39% |
| Val | `k = 3` | **509** | **1.658 (-56.0%)** | 77.02% | 73.92% |
| Test | `k = 1` | 1,141 | 8.222 | **86.65%** | 71.91% |
| Test | `k = 2` | 730 | 5.260 (-36.0%) | 83.56% | **74.17%** |
| Test | `k = 3` | **445** | **3.207 (-61.0%)** | 78.14% | 72.43% |

**Takeaway:** A simple causal `k = 2` or `k = 3` dwell filter cuts Test false alarms by **`36–61%` (`8.22 -> 3.21 FA/min`)** while improving (`71.9% -> 74.2%` at `k = 2`) or preserving (`72.4%` at `k = 3`) simulated outage reduction.
