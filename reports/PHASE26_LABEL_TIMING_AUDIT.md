# Phase 26 — Label Timing & Data Quality Audit (`PHASE26_LABEL_TIMING_AUDIT.md`)

**Audit Scripts:** `scripts/phase0_2_label_audit.py`, `scripts/phase26_p0_p1_audit.py`  
**Event Review Table:** [PHASE26_EVENT_REVIEW.csv](PHASE26_EVENT_REVIEW.csv) (`48` sampled blockage events across all `12` labelled scenarios with `-2.0 s .. +1.0 s` multimodal visual/power/LiDAR review sequences under `../results/real_data/phase26/event_review_seqs/`)  
**Raw JSONs:** `../results/real_data/phase0/label_audit.json`, `../results/real_data/phase26/p0_p1_audit.json`

---

## 1. What We Ran

1. **Multi-Scenario Onset Alignment Audit (`12` blockage scenarios, `50` random events/scenario + full non-censored sweep):** Measured the time and frame offset between the labelled blockage onset (`blocked: 0 -> 1`) and the first `50%`-depth drop in received mmWave power (`pwr_max`) inside `[-2.0 s, +1.0 s]`. Rendered `-2.0 s .. +1.0 s` visual/power contact sheets (`../results/real_data/phase0/label_audit_montages/`).
2. **48-Event Multimodal Inspection (`PHASE26_EVENT_REVIEW.csv`):** Extracted `-2.0 s .. +1.0 s` sequences combining RGB images, YOLO detections, 2D LiDAR min range (`s24–29`), `pwr_max`, raw label codes (`0/1` or `3xx`), and UTC timestamps.
3. **Label Semantics & Sampling Verification (`future_event_labels`):** Audited `0.5 s`, `1.0 s`, and `2.0 s` target semantics (`any blockage in (t, t+h]` vs `exact state at t+h`), sampling frequencies (`5.00–12.05 Hz`), invalid `-1 -> NaN` handling, and duplicate `s22 == s21` exclusion.
4. **±1-Frame Evaluation Sensitivity Audit (`mm6_all_gated_tcn_d48_s0`):** Measured PR-AUC sensitivity under `±1`-frame temporal tolerance without altering official labels.

---

## 2. Results

### 2.1 Label Semantics Verification (`scenario*_episodes.pkl`, `h = 1.0 s`)

`future_event_labels` implements strict open-left causal interval lookahead: **`y_h(t) = 1` iff any valid sample in `(t, t + h]` is blocked** (NOT exact-at-`t+h` and NOT including current frame `t`). Terminal tails where `t + h > t_end` are masked to `NaN` unless a blockage already occurred inside `(t, t_end]`.

| Scenario | Episodes | Rows | Sampling (Hz) | Invalid/NaN Labels | Official Interval `(t, t+1]` Pos% | Exact `t+1s` Pos% | Agreement |
|---|---:|---:|---:|---:|---:|---:|---:|
| `s16` | 150 | 9,827 | *(no UTC ts)* | 0 | — *(frame-count excluded)* | — | — |
| `s17` | 4 | 70,000 | 12.05 | 0 | 7.924% | 2.361% | 0.9413 |
| `s18` | 6 | 120,000 | 12.05 | 0 | 7.430% | — | 0.9432 |
| `s19` | 8 | 160,000 | 9.01 | 0 | 10.359% | 2.951% | 0.9238 |
| `s20` | 4 | 64,254 | 6.02 | 0 | 9.148% | 3.146% | 0.9341 |
| `s21` *(s22 dup excl.)* | 1 | 20,000 | 5.00 | 0 | 10.463% | 3.971% | 0.9162 |
| `s24` | 2 | 40,000 | 9.01 | 0 | 5.072% | 1.706% | 0.9636 |
| `s25` | 5 | 78,549 | 9.01 | 0 | 7.002% | 2.461% | 0.9540 |
| `s26` | 1 | 80,000 | 9.01 | 0 | 8.156% | 2.955% | 0.9474 |
| `s27` | 1 | 100,000 | 9.01 | 0 | 7.186% | 2.269% | 0.9506 |
| `s28` | 1 | 63,824 | 9.01 | 0 | 7.069% | 2.617% | 0.9551 |
| `s29` | 1 | 100,000 | 9.01 | 0 | 6.446% | 2.186% | 0.9568 |

### 2.2 Onset Timing Uncertainty (`label_audit.json`, All Non-Censored Events)

| Scenario | Non-Censored Events | Events w/ Clear RX Drop | Median Offset (`s`) | `[p10, p90]` (`s`) | Median Frame Offset (`IQR`) |
|---|---:|---:|---:|---|---:|
| `s16` | 148 | 148 | `0.000` | `[-0.220, +0.220]` | `0.0` (`[-2.0, 1.0]`) |
| `s17` | 362 | 360 | `0.000` | `[-0.083, 0.000]` | `0.0` (`[0.0, 0.0]`) |
| `s18` | 764 | 754 | `0.000` | `[-0.083, 0.000]` | `0.0` (`[0.0, 0.0]`) |
| `s19` | 1,313 | 1,298 | `0.000` | `[-0.078, 0.000]` | `0.0` (`[0.0, 0.0]`) |
| `s20` | 740 | 604 | `0.000` | `[0.000, 0.000]` | `0.0` (`[0.0, 0.0]`) |
| `s21` | 339 | 327 | `0.000` | `[0.000, 0.000]` | `0.0` (`[0.0, 0.0]`) |
| **`s24`** | 178 | 175 | **`-0.111`** | `[-0.125, 0.000]` | **`-1.0` (`[-1.0, 0.0]`)** |
| **`s25`** | 512 | 506 | **`-0.111`** | `[-0.111, 0.000]` | **`-1.0` (`[-1.0, 0.0]`)** |
| **`s26`** | 527 | 519 | **`-0.111`** | `[-0.111, 0.000]` | **`-1.0` (`[-1.0, 0.0]`)** |
| `s27` | 577 | 569 | `0.000` | `[-0.111, 0.000]` | `0.0` (`[-1.0, 0.0]`) |
| **`s28`** | 361 | 357 | **`-0.111`** | `[-0.112, 0.000]` | **`-1.0` (`[-1.0, 0.0]`)** |
| **`s29`** | 538 | 528 | **`-0.111`** | `[-0.111, 0.000]` | **`-1.0` (`[-1.0, 0.0]`)** |

### 2.3 ±1-Frame Evaluation Sensitivity (`mm6_all_gated_tcn_d48_s0`)

- **Exact official `y_1` PR-AUC:** **`0.7020`**
- **Prediction `max(p[t-1..t+1])` `±1`-frame tolerance PR-AUC:** `0.6620` *(drops because expanding high probabilities widens FP footprint around false alarms)*
- **Label `-1`-frame onset sensitivity PR-AUC:** `0.6810` *(official labels preserved unmodified)*

---

## 3. Interpretation

- **No massive manual label lag corrupts 1–2s prediction:** Scenarios `16–21` exhibit `0.000 s` median offset between visual/official blockage onset and RX power drop, while `s24–29` (`9.01 Hz`) show a systematic **`-1` frame (`-0.111 s`)** early shoulder drop in RX power just before binary blockage flips to `1`.
- **Sub-200 ms sampling jitter (`5–12 Hz`):** `s21` runs at `5.0 Hz` (`200 ms/frame`), whereas `s17–18` run at `12.05 Hz` (`83 ms/frame`) and `s24–29` at `9.01 Hz` (`111 ms/frame`). A fixed `T = 10` frame window spans `2.0 s` on `s21` (`5 Hz`), `1.11 s` on `s24–29`, and `0.83 s` on `s17–18`!
- Because official onset error is at most `±1` frame (`~0.11 s`), **weak 1–2 s recall (`0.112` mean frame recall) is NOT caused by broken blockage labels** — it is caused by missing visual detections, missing link-corridor localization, and fixed `10`-frame short histories.

---

## 4. What Did NOT Work

- Automatically shifting official labels `-1` frame reduces exact threshold alignment (`0.7020 -> 0.6810`); official DeepSense6G labels are retained untouched, with `±1`-frame onset tolerance tested strictly as a **training-only** ablation in Phase 10.

---

## 5. Risks & Unknowns

- **Scenario `s16`** lacks UTC timestamps (`has_timestamp = False`) and cannot support physical time-horizon forecasting `(0.5s, 1.0s, 2.0s)`.

---

## 6. Proposed Next Step

Keep official labels unmodified and address the real physical causes of weak 1–2 s early warning in **Phase 2 (Image-Space Link Corridor Geometry)**, **Phase 3 (Per-Object Trajectory Sequences + Longer 3–5 s History)**, and **Phase 4–5 (Night/Small-Object Detection + End-to-End Image CNN)**.
