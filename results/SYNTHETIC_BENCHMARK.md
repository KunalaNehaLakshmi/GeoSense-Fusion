# Synthetic benchmark results (auto-generated)

> **Synthetic data only.** These numbers validate the pipeline and the *relative* value of its parts under a controlled generator with exact ground truth. They are **not** DeepSense6G results and say nothing about real-world accuracy. The 'black-box vision proxy' uses pixel box features plus the same UE-position input as the geometry models - it is **not** a CNN on images and **not** a reproduction of Charan & Alkhateeb (2022).

Task: onset prediction (link currently clear) at 0.1 / 0.5 / 1.0 s. Metric: average precision (AP). Key configurations: mean ± std over 3 training seeds (B and E use different scenes from A: compare camera-only vs radar/LiDAR across those splits to separate scene difficulty from mounting; the paired columns hold the scenes fixed. Test set is only 6 sequences / ~48 events per split, so differences below ~0.03 AP should not be read as real).

## 1. Prediction quality (AP)

| Config | params | A 0.5s | A 1.0s | B (other scenes) | E (other scenes) | **B paired** | **E paired** | weather 0.5 | weather 0.9 | sensor outages |
|---|---|---|---|---|---|---|---|---|---|---|
| power_gru (2018-style wireless-only) | 24963 | 0.148 | 0.238 | 0.123 | 0.125 | 0.148 | 0.148 | 0.148 | 0.148 | 0.110 |
| pixel_gru (black-box vision proxy) | 30963 | 0.207 ± 0.007 | 0.389 ± 0.014 | 0.153 ± 0.013 | 0.218 ± 0.005 | 0.207 ± 0.020 | 0.174 ± 0.016 | 0.207 ± 0.005 | 0.109 ± 0.003 | 0.196 ± 0.022 |
| geom_cam_gru | 30435 | 0.641 ± 0.004 | 0.694 ± 0.006 | 0.598 ± 0.023 | 0.507 ± 0.019 | 0.624 ± 0.007 | 0.619 ± 0.004 | 0.612 ± 0.006 | 0.108 ± 0.004 | 0.432 ± 0.021 |
| geom_radar_gru | 30435 | 0.612 | 0.719 | 0.556 | 0.460 | 0.606 | 0.662 | 0.612 | 0.655 | 0.363 |
| geom_lidar_gru | 30435 | 0.626 | 0.633 | 0.592 | 0.545 | 0.628 | 0.636 | 0.577 | 0.562 | 0.454 |
| full_concat_gru | 39075 | 0.715 ± 0.021 | 0.760 ± 0.019 | 0.717 ± 0.010 | 0.587 ± 0.010 | 0.690 ± 0.041 | 0.700 ± 0.016 | 0.691 ± 0.031 | 0.690 ± 0.032 | 0.559 ± 0.007 |
| full_gated_gru | 27316 | 0.741 ± 0.003 | 0.767 ± 0.019 | 0.699 ± 0.015 | 0.608 ± 0.008 | 0.728 ± 0.007 | 0.707 ± 0.007 | 0.713 ± 0.010 | 0.709 ± 0.006 | 0.572 ± 0.017 |
| full_transformer_gru | 63171 | 0.716 ± 0.011 | 0.713 ± 0.030 | 0.668 ± 0.026 | 0.562 ± 0.024 | 0.715 ± 0.015 | 0.705 ± 0.015 | 0.707 ± 0.008 | 0.678 ± 0.003 | 0.545 ± 0.029 |
| full_transformer_cnnlstm | 83843 | 0.707 | 0.750 | 0.739 | 0.595 | 0.699 | 0.705 | 0.677 | 0.675 | 0.538 |
| full_transformer_ssm | 77715 | 0.715 ± 0.039 | 0.725 ± 0.027 | 0.683 ± 0.012 | 0.562 ± 0.052 | 0.702 ± 0.016 | 0.692 ± 0.034 | 0.699 ± 0.017 | 0.666 ± 0.025 | 0.495 ± 0.053 |

## 2. Heads (same transformer fusion, same input)

| Head | params | latency ms (batch 1, CPU) |
|---|---|---|
| gru | 63171 | 1.0 |
| cnn_lstm | 83843 | 1.1 |
| ssm | 77715 | 2.4 |

## 3. Missing-modality robustness (AP @0.5 s, test_A; feature groups removed at inference)

| Model | none | camera geometry | radar | lidar | camera+lidar | all geometry (power+gps only) |
|---|---|---|---|---|---|---|
| full_concat_gru | 0.715 ± 0.021 | 0.710 ± 0.008 | 0.712 ± 0.023 | 0.702 ± 0.024 | 0.672 ± 0.026 | 0.114 ± 0.005 |
| full_gated_gru | 0.741 ± 0.003 | 0.718 ± 0.007 | 0.727 ± 0.017 | 0.727 ± 0.026 | 0.681 ± 0.013 | 0.122 ± 0.004 |
| full_transformer_gru | 0.716 ± 0.011 | 0.689 ± 0.015 | 0.703 ± 0.006 | 0.696 ± 0.008 | 0.634 ± 0.005 | 0.111 ± 0.001 |
| full_transformer_ssm | 0.715 ± 0.039 | 0.694 ± 0.028 | 0.696 ± 0.031 | 0.689 ± 0.047 | 0.613 ± 0.078 | 0.109 ± 0.005 |

## 4. Handoff outage - cost-tuned threshold (validation-tuned)

Reactive recovery = 100 ms detect + 50 ms switch; false alarm = 10 ms. Because a false alarm is cheap relative to a missed event, **this metric saturates (~85-95 %) for any predictor with high recall and cannot rank methods**; use section 5.

| Strategy | split | events | success | missed | false alarms | reduction % [95% CI over sequences] |
|---|---|---|---|---|---|---|
| reactive (never predicts) | test_A | 48 | 0 | 48 | 0 | 0.0 [0.0, 0.0] |
| reactive (never predicts) | test_B | 44 | 0 | 44 | 0 | 0.0 [0.0, 0.0] |
| reactive (never predicts) | test_w09 | 48 | 0 | 48 | 0 | 0.0 [0.0, 0.0] |
| reactive (never predicts) | test_out | 42 | 0 | 42 | 0 | 0.0 [0.0, 0.0] |
| classical power-drop rule | test_A | 48 | 14 | 0 | 62 | 65.0 [55.3, 71.5] |
| classical power-drop rule | test_B | 44 | 9 | 1 | 53 | 57.6 [54.1, 61.0] |
| classical power-drop rule | test_w09 | 48 | 14 | 0 | 62 | 65.0 [55.3, 71.5] |
| classical power-drop rule | test_out | 42 | 9 | 0 | 64 | 57.3 [52.8, 62.2] |
| geometry rule (raw MC prob, no learning) | test_A | 48 | 47 | 1 | 72 | 87.9 [83.7, 91.9] |
| geometry rule (raw MC prob, no learning) | test_B | 44 | 43 | 1 | 67 | 87.5 [80.3, 92.0] |
| geometry rule (raw MC prob, no learning) | test_w09 | 48 | 47 | 1 | 86 | 86.0 [82.4, 89.2] |
| geometry rule (raw MC prob, no learning) | test_out | 42 | 41 | 1 | 85 | 84.1 [79.5, 89.0] |
| oracle (upper bound) | test_A | 48 | 48 | 0 | 0 | 100.0 [100.0, 100.0] |
| oracle (upper bound) | test_B | 44 | 43 | 1 | 0 | 97.7 [93.2, 100.0] |
| oracle (upper bound) | test_w09 | 48 | 48 | 0 | 0 | 100.0 [100.0, 100.0] |
| oracle (upper bound) | test_out | 42 | 41 | 1 | 0 | 97.6 [92.3, 100.0] |
| power_gru (2018-style wireless-only) | test_A | 48 | 38 | 10 | 181 | 54.0 [43.4, 62.6] |
| power_gru (2018-style wireless-only) | test_B | 44 | 40 | 4 | 176 | 64.0 [54.6, 71.4] |
| power_gru (2018-style wireless-only) | test_w09 | 48 | 38 | 10 | 181 | 54.0 [43.4, 62.6] |
| power_gru (2018-style wireless-only) | test_out | 42 | 35 | 7 | 172 | 56.0 [45.4, 65.4] |
| pixel_gru (black-box vision proxy) | test_A | 48 | 48 | 0 | 240 | 66.7 [58.3, 72.6] |
| pixel_gru (black-box vision proxy) | test_B | 44 | 41 | 3 | 257 | 53.9 [46.8, 60.3] |
| pixel_gru (black-box vision proxy) | test_w09 | 48 | 48 | 0 | 376 | 47.8 [37.6, 55.3] |
| pixel_gru (black-box vision proxy) | test_out | 42 | 40 | 2 | 230 | 58.7 [53.2, 63.5] |
| geom_cam_gru | test_A | 48 | 41 | 7 | 89 | 73.1 [65.0, 81.1] |
| geom_cam_gru | test_B | 44 | 40 | 4 | 81 | 78.5 [75.9, 81.1] |
| geom_cam_gru | test_w09 | 48 | 24 | 24 | 115 | 34.0 [15.2, 56.5] |
| geom_cam_gru | test_out | 42 | 37 | 5 | 101 | 72.1 [63.4, 80.1] |
| full_concat_gru | test_A | 48 | 46 | 2 | 54 | 88.3 [83.4, 93.0] |
| full_concat_gru | test_B | 44 | 37 | 7 | 30 | 79.4 [67.4, 90.3] |
| full_concat_gru | test_w09 | 48 | 44 | 4 | 68 | 82.2 [73.9, 89.0] |
| full_concat_gru | test_out | 42 | 37 | 5 | 56 | 79.2 [67.4, 89.2] |
| full_gated_gru | test_A | 48 | 47 | 1 | 66 | 88.7 [84.4, 91.9] |
| full_gated_gru | test_B | 44 | 36 | 8 | 44 | 75.0 [69.0, 81.1] |
| full_gated_gru | test_w09 | 48 | 46 | 2 | 75 | 85.4 [77.6, 90.9] |
| full_gated_gru | test_out | 42 | 39 | 3 | 66 | 82.4 [75.0, 88.2] |
| full_transformer_gru | test_A | 48 | 46 | 2 | 66 | 86.7 [79.1, 91.8] |
| full_transformer_gru | test_B | 44 | 42 | 2 | 53 | 87.3 [80.4, 93.2] |
| full_transformer_gru | test_w09 | 48 | 47 | 1 | 69 | 88.3 [83.9, 92.1] |
| full_transformer_gru | test_out | 42 | 41 | 1 | 76 | 85.6 [80.8, 90.0] |
| full_transformer_ssm | test_A | 48 | 48 | 0 | 69 | 90.4 [88.4, 92.4] |
| full_transformer_ssm | test_B | 44 | 41 | 3 | 57 | 84.4 [78.6, 90.8] |
| full_transformer_ssm | test_w09 | 48 | 46 | 2 | 72 | 85.8 [81.5, 89.9] |
| full_transformer_ssm | test_out | 42 | 41 | 1 | 76 | 85.6 [81.5, 89.4] |

## 5. Handoff operating points - success rate at a fixed false-alarm budget (threshold chosen on validation)

Success = handoff completed before the link dropped. Thresholds are tuned on only 5 validation sequences, so the *realised* false-alarm rate on test can differ from the budget; compare strategies at their realised FA/min. ⚠ = budget unattainable on validation (fallback threshold 1.0) or test FA/min > 2x budget.

| Strategy | budget FA/min | split | success rate | FA/min (test) | outage reduction % | |
|---|---|---|---|---|---|---|
| classical power-drop rule | 2.0 | test_A | 0.17 | 6.5 | 36.7 | ⚠ |
| classical power-drop rule | 2.0 | test_B | 0.07 | 6.2 | 32.8 | ⚠ |
| classical power-drop rule | 2.0 | test_w09 | 0.17 | 6.5 | 36.7 | ⚠ |
| classical power-drop rule | 2.0 | test_out | 0.12 | 9.0 | 33.2 | ⚠ |
| classical power-drop rule | 6.0 | test_A | 0.17 | 6.5 | 36.7 | ⚠ |
| classical power-drop rule | 6.0 | test_B | 0.07 | 6.2 | 32.8 | ⚠ |
| classical power-drop rule | 6.0 | test_w09 | 0.17 | 6.5 | 36.7 | ⚠ |
| classical power-drop rule | 6.0 | test_out | 0.12 | 9.0 | 33.2 | ⚠ |
| geometry rule (raw MC prob, no learning) | 2.0 | test_A | 0.81 | 8.0 | 76.8 | ⚠ |
| geometry rule (raw MC prob, no learning) | 2.0 | test_B | 0.80 | 6.2 | 75.6 | ⚠ |
| geometry rule (raw MC prob, no learning) | 2.0 | test_w09 | 0.81 | 7.8 | 76.9 | ⚠ |
| geometry rule (raw MC prob, no learning) | 2.0 | test_out | 0.79 | 8.0 | 73.5 | ⚠ |
| geometry rule (raw MC prob, no learning) | 6.0 | test_A | 0.81 | 8.0 | 76.8 | ⚠ |
| geometry rule (raw MC prob, no learning) | 6.0 | test_B | 0.80 | 6.2 | 75.6 | ⚠ |
| geometry rule (raw MC prob, no learning) | 6.0 | test_w09 | 0.81 | 7.8 | 76.9 | ⚠ |
| geometry rule (raw MC prob, no learning) | 6.0 | test_out | 0.79 | 8.0 | 73.5 | ⚠ |
| oracle (upper bound) | 2.0 | test_A | 1.00 | 0.0 | 100.0 |  |
| oracle (upper bound) | 2.0 | test_B | 0.98 | 0.0 | 97.7 |  |
| oracle (upper bound) | 2.0 | test_w09 | 1.00 | 0.0 | 100.0 |  |
| oracle (upper bound) | 2.0 | test_out | 0.98 | 0.0 | 97.6 |  |
| oracle (upper bound) | 6.0 | test_A | 1.00 | 0.0 | 100.0 |  |
| oracle (upper bound) | 6.0 | test_B | 0.98 | 0.0 | 97.7 |  |
| oracle (upper bound) | 6.0 | test_w09 | 1.00 | 0.0 | 100.0 |  |
| oracle (upper bound) | 6.0 | test_out | 0.98 | 0.0 | 97.6 |  |
| power_gru (2018-style wireless-only) | 2.0 | test_A | 0.06 | 1.5 | 5.4 |  |
| power_gru (2018-style wireless-only) | 2.0 | test_B | 0.07 | 1.8 | 5.8 |  |
| power_gru (2018-style wireless-only) | 2.0 | test_w09 | 0.06 | 1.5 | 5.4 |  |
| power_gru (2018-style wireless-only) | 2.0 | test_out | 0.10 | 0.8 | 9.0 |  |
| power_gru (2018-style wireless-only) | 6.0 | test_A | 0.23 | 6.2 | 19.4 |  |
| power_gru (2018-style wireless-only) | 6.0 | test_B | 0.23 | 7.0 | 18.6 |  |
| power_gru (2018-style wireless-only) | 6.0 | test_w09 | 0.23 | 6.2 | 19.4 |  |
| power_gru (2018-style wireless-only) | 6.0 | test_out | 0.21 | 2.2 | 20.0 |  |
| pixel_gru (black-box vision proxy) | 2.0 | test_A | 0.31 | 6.5 | 27.6 | ⚠ |
| pixel_gru (black-box vision proxy) | 2.0 | test_B | 0.14 | 3.0 | 11.9 |  |
| pixel_gru (black-box vision proxy) | 2.0 | test_w09 | 0.00 | 0.0 | 0.0 |  |
| pixel_gru (black-box vision proxy) | 2.0 | test_out | 0.12 | 3.0 | 10.0 |  |
| pixel_gru (black-box vision proxy) | 6.0 | test_A | 0.40 | 11.0 | 33.5 |  |
| pixel_gru (black-box vision proxy) | 6.0 | test_B | 0.23 | 4.8 | 20.0 |  |
| pixel_gru (black-box vision proxy) | 6.0 | test_w09 | 0.00 | 0.0 | 0.0 |  |
| pixel_gru (black-box vision proxy) | 6.0 | test_out | 0.24 | 5.2 | 20.5 |  |
| geom_cam_gru | 2.0 | test_A | 0.71 | 5.0 | 68.1 | ⚠ |
| geom_cam_gru | 2.0 | test_B | 0.68 | 3.0 | 66.1 |  |
| geom_cam_gru | 2.0 | test_w09 | 0.00 | 0.0 | 0.0 |  |
| geom_cam_gru | 2.0 | test_out | 0.50 | 2.2 | 48.6 |  |
| geom_cam_gru | 6.0 | test_A | 0.81 | 11.5 | 74.9 |  |
| geom_cam_gru | 6.0 | test_B | 0.80 | 7.2 | 75.0 |  |
| geom_cam_gru | 6.0 | test_w09 | 0.00 | 0.0 | 0.0 |  |
| geom_cam_gru | 6.0 | test_out | 0.71 | 9.0 | 65.7 |  |
| full_concat_gru | 2.0 | test_A | 0.69 | 3.8 | 66.7 |  |
| full_concat_gru | 2.0 | test_B | 0.59 | 1.5 | 57.9 |  |
| full_concat_gru | 2.0 | test_w09 | 0.77 | 4.5 | 74.6 | ⚠ |
| full_concat_gru | 2.0 | test_out | 0.60 | 4.5 | 56.7 | ⚠ |
| full_concat_gru | 6.0 | test_A | 0.75 | 7.2 | 71.0 |  |
| full_concat_gru | 6.0 | test_B | 0.70 | 3.5 | 68.1 |  |
| full_concat_gru | 6.0 | test_w09 | 0.83 | 9.5 | 78.1 |  |
| full_concat_gru | 6.0 | test_out | 0.74 | 8.2 | 68.6 |  |
| full_gated_gru | 2.0 | test_A | 0.52 | 2.2 | 50.8 |  |
| full_gated_gru | 2.0 | test_B | 0.41 | 1.0 | 39.8 |  |
| full_gated_gru | 2.0 | test_w09 | 0.62 | 2.5 | 61.1 |  |
| full_gated_gru | 2.0 | test_out | 0.43 | 2.0 | 41.6 |  |
| full_gated_gru | 6.0 | test_A | 0.79 | 8.2 | 74.6 |  |
| full_gated_gru | 6.0 | test_B | 0.61 | 4.5 | 58.3 |  |
| full_gated_gru | 6.0 | test_w09 | 0.85 | 10.2 | 79.7 |  |
| full_gated_gru | 6.0 | test_out | 0.74 | 8.0 | 68.7 |  |
| full_transformer_gru | 2.0 | test_A | 0.10 | 0.2 | 10.3 |  |
| full_transformer_gru | 2.0 | test_B | 0.05 | 0.2 | 4.4 |  |
| full_transformer_gru | 2.0 | test_w09 | 0.62 | 4.5 | 60.0 | ⚠ |
| full_transformer_gru | 2.0 | test_out | 0.14 | 1.8 | 13.2 |  |
| full_transformer_gru | 6.0 | test_A | 0.77 | 5.8 | 73.9 |  |
| full_transformer_gru | 6.0 | test_B | 0.75 | 2.5 | 73.3 |  |
| full_transformer_gru | 6.0 | test_w09 | 0.90 | 8.5 | 84.9 |  |
| full_transformer_gru | 6.0 | test_out | 0.69 | 5.5 | 65.6 |  |
| full_transformer_ssm | 2.0 | test_A | 0.73 | 2.2 | 71.7 |  |
| full_transformer_ssm | 2.0 | test_B | 0.61 | 1.0 | 60.5 |  |
| full_transformer_ssm | 2.0 | test_w09 | 0.77 | 3.8 | 75.0 |  |
| full_transformer_ssm | 2.0 | test_out | 0.55 | 2.8 | 53.0 |  |
| full_transformer_ssm | 6.0 | test_A | 0.90 | 6.5 | 86.0 |  |
| full_transformer_ssm | 6.0 | test_B | 0.77 | 3.8 | 74.8 |  |
| full_transformer_ssm | 6.0 | test_w09 | 0.88 | 7.2 | 83.5 |  |
| full_transformer_ssm | 6.0 | test_out | 0.83 | 6.2 | 79.4 |  |

## 6. Sensitivity to the cost of a false alarm (60 ms instead of 10 ms, threshold re-tuned)

| Strategy | success | missed | false alarms | reduction % [CI] |
|---|---|---|---|---|
| classical power-drop rule | 9/48 | 3 | 31 | 17.9 [0.3, 32.4] |
| pixel_gru (black-box vision proxy) | 6/48 | 42 | 8 | 5.8 [-5.8, 20.7] |
| full_transformer_gru | 44/48 | 4 | 45 | 54.2 [40.0, 63.8] |

## 7. World-frame position error vs exact ground truth: BEST matching track per true object (median m, p90) and tracks per object (1.0 = no duplicates)

| Split | camera | radar | lidar | fused |
|---|---|---|---|---|
| test_A | 0.156 (p90 0.88) · 0.86/obj | 0.110 (p90 0.26) · 1.12/obj | 0.016 (p90 0.13) · 1.08/obj | 0.022 (p90 0.11) · 1.37/obj |
| test_B | 0.158 (p90 0.83) · 0.94/obj | 0.110 (p90 0.27) · 1.12/obj | 0.018 (p90 0.09) · 1.12/obj | 0.022 (p90 0.09) · 1.37/obj |
| test_E | 0.136 (p90 0.82) · 0.96/obj | 0.116 (p90 0.28) · 1.11/obj | 0.019 (p90 0.10) · 1.07/obj | 0.024 (p90 0.10) · 1.35/obj |
| test_Bp | 0.161 (p90 0.85) · 0.96/obj | 0.108 (p90 0.26) · 1.10/obj | 0.016 (p90 0.12) · 1.08/obj | 0.022 (p90 0.11) · 1.41/obj |
| test_Ep | 0.167 (p90 0.86) · 0.99/obj | 0.109 (p90 0.27) · 1.11/obj | 0.017 (p90 0.13) · 1.09/obj | 0.024 (p90 0.11) · 1.37/obj |
| test_w05 | 0.162 (p90 0.88) · 0.86/obj | 0.114 (p90 0.27) · 1.11/obj | 0.017 (p90 0.12) · 1.09/obj | 0.022 (p90 0.12) · 1.38/obj |
| test_w09 | no tracks / sensor down | 0.112 (p90 0.26) · 1.10/obj | 0.017 (p90 0.13) · 1.07/obj | 0.021 (p90 0.12) · 1.14/obj |
| test_out | 0.158 (p90 0.86) · 0.89/obj | 0.113 (p90 0.27) · 1.13/obj | 0.017 (p90 0.10) · 1.11/obj | 0.025 (p90 0.16) · 1.27/obj |
