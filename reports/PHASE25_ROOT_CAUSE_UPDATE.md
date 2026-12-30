# Phase 25 Root-Cause Update & Critical ALL11 Discrepancy Audit

**Date:** 2026-11-30  
**Scope:** Re-verification of preserved Phase 22/23/24 baselines ([immutable_baseline_registry.json](../results/real_data/phase25/immutable_baseline_registry.json)), 15-point structural failure diagnosis, and full root-cause audit of the ALL11 Val-vs-Test gap ([part2_3_diagnosis.json](../results/real_data/phase25/part2_3_diagnosis.json)).

---

## 1. Preserved Baseline Integrity & Label Audit

- **Checkpoint Verification:** All `23` Phase 22 and Phase 24 checkpoints match their Phase 24 SHA256 hashes identically (`all_existing_hashes_verified = True`), and were left unmodified.
- **Label Causal Integrity (`34` episodes audited across ALL11):**
  - `checked_episodes = 34`
  - `monotonic_ok = True` (`y_0.5 <= y_1 <= y_2` across all valid rows)
  - `horizon_1s_mismatch = 0` (`future_event_labels(..., 1.0)` exact match)
  - `nan_end_ok = True` (terminal truncated windows masked cleanly with `NaN`)

### Scenario Prevalence, Sample Cadence & Modality Availability (`part2_3_diagnosis.json`)

| Split | Scenario | Episodes | Rows | Duration (min) | FPS | Events | `y_0.5` Pos% | `y_1` Pos% | `y_2` Pos% | `lid_ok` Rate |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Train | s17 | 4 | 70,000 | 99.03 | 12.05 | 362 | 2.728% | 5.721% | 11.177% | `0.00` |
| Train | s18 | 6 | 120,000 | 169.84 | 12.05 | 765 | 3.404% | 7.207% | 13.961% | `0.00` |
| Train | s19 | 8 | 160,000 | 304.84 | 9.41 | 1,316 | 3.401% | 7.120% | 13.898% | `0.00` |
| Train | s25 | 5 | 78,549 | 146.47 | 9.01 | 512 | 2.660% | 5.900% | 11.570% | `1.00` |
| Train | s26 | 1 | 80,000 | 149.06 | 9.01 | 527 | 2.703% | 6.012% | 11.798% | `1.00` |
| Train | s29 | 1 | 100,000 | 185.41 | 9.01 | 538 | 2.202% | 4.885% | 9.594% | `1.00` |
| **Val** | **s20** | **4** | **64,254** | **188.72** | **6.02** | **740** | **3.098%** | **6.993%** | **13.822%** | **`0.00`** |
| **Val** | **s28** | **1** | **63,824** | **118.28** | **9.01** | **361** | **2.315%** | **5.133%** | **9.944%** | **`1.00`** |
| **Test** | **s21** | **1** | **20,000** | **62.51** | **5.00** | **339** | **3.799%** | **8.467%** | **16.747%** | **`0.00`** |
| **Test** | **s24** | **2** | **40,000** | **76.26** | **9.01** | **178** | **1.780%** | **3.892%** | **7.715%** | **`1.00`** |
| **Test** | **s27** | **1** | **100,000** | **185.33** | **9.01** | **577** | **2.368%** | **5.292%** | **10.436%** | **`1.00`** |

---

## 2. Critical ALL11 Discrepancy Audit (Why Phase 24 Had `Val = 0.2613` vs `Test = 0.5214`)

Direct re-evaluation of the saved Phase 24 checkpoint `all11_p24_l2d_pwr64_bal25` (seeds `0, 1, 2`) proved four concrete technical causes — **no data leakage**:

1. **Structural Modality-Coverage Asymmetry (`49.8%` Val vs `87.5%` Test LiDAR):**
   - Validation is balanced roughly 50/50 between `s20` (`64,254` raw rows, `lid_ok = 0.0`) and `s28` (`63,824` raw rows, `lid_ok = 1.0`).
   - Held-out Test is **87.5% LiDAR-present** (`s24` `40,000` + `s27` `100,000` with `lid_ok = 1.0`) vs only 12.5% LiDAR-absent (`s21` `20,000` with `lid_ok = 0.0`).
2. **Collapse of the LiDAR-Absent Branch Inside Shared Fusion:**
   - Evaluating `all11_p24_l2d_pwr64_bal25` separately shows:
     - `val_s20_no_lidar` `1s PR-AUC = 0.1703` (`s0`) — far below standalone Power-64 (`0.3215` Val).
     - `val_s28_with_lidar` `1s PR-AUC = 0.5557` (`s0`), **dropping to `0.3318`** under `val_s28_forced_drop_lidar` (`test_s24: 0.4602 -> 0.1834`, `test_s27: 0.7233 -> 0.2918`, `test_s21_no_lidar: 0.2056`).
   - Cause: The tabular fusion model lacked the 64-beam CNN spatial encoder and allowed 2D LiDAR features (`lid_ok=1` in ~42% of training rows) to dominate shared fusion gradients, starving the power-only pathway.
3. **Cross-Regime Probability Calibration Interference (`ECE` Clash):**
   - With `ClassBalancedBatchSampler(0.25)`, raw uncalibrated logits had severe overconfidence in LiDAR-present scenarios (`val_s28 raw ECE = 0.2277`, `test_s24 raw ECE = 0.1891`) while `val_s20` had `raw ECE = 0.0105` (`test_s21 raw ECE = 0.0152`).
   - Fitting a **single pooled Val Platt scaler** improved `val_combined ECE` (`0.1237 -> 0.0115`) while **degrading `lid_ok=0` calibration** (`val_s20 ECE: 0.0105 -> 0.0358`, `test_s21 ECE: 0.0152 -> 0.0464`) and inverting logit rankings across mixed regimes.
   - **Remedy Validated in Stage F:** Fit separate Val-only Platt calibrators (`no_lid` vs `with_lid`).
4. **Cross-Scenario Sensor Distribution Shift (`part2_3_diagnosis.json`):**
   - `lid_n_valid` shifted strongly across splits (`train mean=-0.000, std=0.6518`; `val mean=-1.6231, std=1.7407`; `test mean=-0.4429, std=0.7225`).
   - Absolute `pwr_max` shifted (`train=0.000`, `val=0.3146`, `test=1.0582`), whereas relative causal attenuation features like `pow_drop20` (`train=-0.0065`, `val=-0.0471`, `test=0.0642`) remained nearly invariant — motivating the Phase 25 causal `POWER64_P25_COLS` (25 features) and `SpatialPower64PlusLidarResidual` design.

---

## 3. Summary of Verified Bottlenecks Across Other Tracks

- **Power-Only (`stage_b`):** Phase 24 (`all11_pwr64_hybrid_tcn`) already used 64 beams + 17 features (`Test y_1 = 0.3109 ± 0.0063`), but missed causal per-step SNR proxies, spatial peak velocity/concentration, beam entropy, and spectral/pre-drop ripple asymmetry added in `POWER64_P25_COLS` (25 features + 5-channel `(L, 5, 64)` sequence).
- **MM6 Multimodal & Handoff False Alarms (`stage_e`):** Aggressive positive-class oversampling (`pos_frac >= 0.35`) and weighted BCE (`cap20`) distorted raw probabilities (`rawECE = 0.0731–0.4201`), and frame-by-frame triggering without EMA smoothing or confirmation steps produced `2.01–11.98 FA/min` in simulated handoff runs.
- **2D LiDAR Seed Instability (`stage_d`):** `p22_bev_cnn_gru_ref` achieved strong `s0`, but across 3 seeds suffered high variance (`Test y_1 = 0.6757 ± 0.0705`, `s1 = 0.5779`) and sensitivity to 20–40% BEV cell dropout (`0.7394 -> 0.6224 / 0.4222`).
- **MM6 Tracker & Onset Audit (`stage_c`):** Lower-confidence ByteTrack (`conf=0.15`) increased active track rate on `s21` (`0.3847 -> 0.4747`) but lowered downstream linear blockage AP (`0.3239 -> 0.2571`) due to noisy background tracks. DeepSORT (`conf=0.25`) remained superior on downstream blockage prediction.
