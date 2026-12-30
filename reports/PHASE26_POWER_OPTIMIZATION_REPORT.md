# Phase 26 mmWave Power Optimization & Physics Analysis (`PHASE26_POWER_OPTIMIZATION_REPORT.md`)

**Sources:** `../src/geosense/data/phase26_power_lidar.py`, `../results/real_data/phase26/phase6_7_8/power64_noise_analysis.json`, and `../results/real_data/phase26/phase6_7_8/phase6_power_results.json`.

---

## 1. Realistic Signal & Pre-Onset Noise Characterization (`6` Scenarios: `s17, s19, s20, s25, s26, s28`)

Measured directly from clean non-blocked frames and `-1.5 s` to `0.0 s` pre-onset intervals (`power64_noise_analysis.json`):

| Metric | Non-Blocked Baseline | Pre-Onset (`-1.5 s .. 0 s`) / Range | Interpretation |
|---|---:|---:|---|
| Mean step log-RMS `d1` | `0.06009` | Per-scene `0.0192` (`s28`) to `0.12986` (`s20`) | Multipath scintillation & fast fading vary `6.8x` across scenes |
| Mean non-blocked MAD `d1` | `0.02156` | — | Persistent frame-to-frame stochastic jitter |
| Spike rate (`> 3 * MAD`) | `0.688%` (`0.00688`) | `0.033%` (`s28`) to `1.232%` (`s20`) | Heavy-tailed impulse drops occur spontaneously even with no blocker |
| Dominant beam-switch rate | `0.32363` | **`0.37940`** (`+0.0558`) | Modest pre-blockage beam switching signature exists physically |
| Neighbor beam asymmetry | `0.16330` | `0.16337` | Negligible spatial beam-skew separation |
| Causal `smooth_rel_atten` (`med3 / ema20`) | `+0.00698` | **`-0.02613`** (`-0.0331` drop) | Real pre-onset attenuation signature, predominantly within `<0.5 s` |

---

## 2. Phase 26 Causal Denoising & Neighbor-Beam Physics (`33` Features, `7` Beam Channels)

`compute_causal_power64_p26` extends the `25` Phase 25 features with `8` strictly causal features (`p64_smooth_rel_atten`, `p64_smooth_ema_d1`, `p64_outlier_spike_flag`, `p64_nbr_left_ratio`, `p64_nbr_right_ratio`, `p64_nbr_asym`, `p64_nbr_energy_drift`, `p64_beam_ang_spread`) plus 2 extra beam channels (`rolling-median(3)` relative to `EMA(20)` and causal `EMA(5)` log-derivative) in `Power64HybridPredictor` across `all_11_scenarios_sensor` (Test `[21, 24, 27]`):

| Branch | Seed 0 `Test y_1` | Seed 1 `Test y_1` | Seed 2 `Test y_1` | 3-Seed `Test y_1` | Test `y_0.5 / y_2` (Seed 0) | Sim Outage Red (Seed 1) |
|---|---:|---:|---:|---:|---|---|
| `all11_p25_hybrid_tcn` (`25` feats, `5` ch) | 0.3508 | 0.3522 | 0.3518 | **`0.3516 ± 0.0006`** | `0.5700 / 0.2790` | 76.75% @ 3.44 FA/min |
| `all11_p26_hybrid_tcn` (`33` feats, `7` ch) | 0.3505 | 0.3523 | **0.3534** | **`0.3521 ± 0.0012`** | `0.5704 / 0.2794` | 78.15% @ 3.93 FA/min |
| **`dev_no18_29_p26_hybrid_tcn_s0`** (zero-leakage Val `[19, 20, 26, 28]`) | Val `y_1 = 0.3337` | — | — | `95% CI [0.2353, 0.4339]` | Val `y_0.5 = 0.4255, y_2 = 0.3002` | — |

- **Paired block bootstrap (`p26` minus `p25`):**
  - Validation `y_1`: `-0.0078` (`95% CI [-0.0127, -0.0026]`)
  - Test `y_1`: **`-0.0009` (`95% CI [-0.0053, +0.0035]`, excludes_zero = false)**
- **Physical Conclusion (Fresnel Diffraction Limit):** From Phase 22 (`0.054` chance) -> Phase 24 (`0.311`) -> Phase 25 (`0.351`) -> Phase 26 (`0.352`, `y_0.5 = 0.570`), mmWave RF power alone reaches **saturation at ~`0.35` (`1 s`) / `0.57` (`0.5 s`)**. In real propagation, a blocker must enter the sub-meter Fresnel ellipsoid (`< 0.3–0.5 s` before full shadowing) before multipath scintillation yields to systematic diffraction attenuation, so RF power acts primarily as a short-horizon (`<0.5 s`) confirmation modality rather than a `1–2 s` early-warning sensor.
