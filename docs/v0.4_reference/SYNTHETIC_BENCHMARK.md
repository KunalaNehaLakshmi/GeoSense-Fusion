# Synthetic benchmark results (auto-generated)

> **Synthetic data only.** These numbers validate the pipeline and the *relative* value of its parts under a controlled generator with exact ground truth. They are **not** DeepSense6G results and say nothing about real-world accuracy. The 'black-box vision proxy' uses pixel box features plus the same UE-position input as the geometry models - it is **not** a CNN on images and **not** a reproduction of Charan & Alkhateeb (2022).

Task: onset prediction (link currently clear) at 0.1 / 0.5 / 1.0 s. Metric: average precision (AP). Key configurations: mean ± std over 3 training seeds (test set is only 6 sequences / ~48 events per split, so differences below ~0.03 AP should not be read as real).

## 1. Prediction quality (AP)

| Config | params | A 0.5s | A 1.0s | B (unseen camera pose) 0.5s | weather 0.5, 0.5s | weather 0.9, 0.5s |
|---|---|---|---|---|---|---|
| power_gru (2018-style wireless-only) | 24963 | 0.131 | 0.249 | 0.090 | 0.131 | 0.131 |
| pixel_gru (black-box vision proxy) | 31059 | 0.210 ± 0.009 | 0.376 ± 0.028 | 0.140 ± 0.018 | 0.212 ± 0.009 | 0.118 ± 0.006 |
| geom_cam_gru | 30531 | 0.586 ± 0.022 | 0.672 ± 0.005 | 0.397 ± 0.016 | 0.580 ± 0.019 | 0.117 ± 0.007 |
| geom_radar_gru | 30435 | 0.607 | 0.710 | 0.558 | 0.622 | 0.621 |
| geom_lidar_gru | 30435 | 0.631 | 0.704 | 0.638 | 0.652 | 0.616 |
| full_concat_gru | 39171 | 0.728 ± 0.021 | 0.764 ± 0.003 | 0.701 ± 0.014 | 0.735 ± 0.009 | 0.719 ± 0.006 |
| full_gated_gru | 27412 | 0.725 ± 0.018 | 0.754 ± 0.004 | 0.697 ± 0.032 | 0.730 ± 0.010 | 0.675 ± 0.031 |
| full_transformer_gru | 63267 | 0.707 ± 0.018 | 0.758 ± 0.028 | 0.687 ± 0.025 | 0.709 ± 0.026 | 0.686 ± 0.022 |
| full_transformer_cnnlstm | 83939 | 0.709 | 0.757 | 0.669 | 0.713 | 0.656 |
| full_transformer_ssm | 77811 | 0.709 ± 0.022 | 0.750 ± 0.033 | 0.672 ± 0.044 | 0.712 ± 0.015 | 0.686 ± 0.015 |

## 2. Heads (same transformer fusion, same input)

| Head | params | latency ms (batch 1, CPU) |
|---|---|---|
| gru | 63267 | 0.8 |
| cnn_lstm | 83939 | 0.9 |
| ssm | 77811 | 1.8 |

## 3. Missing-modality robustness (AP @0.5 s, test_A; feature groups removed at inference)

| Model | none | camera geometry | radar | lidar | camera+lidar | all geometry (power+gps only) |
|---|---|---|---|---|---|---|
| full_concat_gru | 0.728 ± 0.021 | 0.709 ± 0.016 | 0.679 ± 0.016 | 0.716 ± 0.006 | 0.648 ± 0.005 | 0.115 ± 0.010 |
| full_gated_gru | 0.725 ± 0.018 | 0.719 ± 0.024 | 0.666 ± 0.002 | 0.695 ± 0.020 | 0.653 ± 0.020 | 0.115 ± 0.005 |
| full_transformer_gru | 0.707 ± 0.018 | 0.695 ± 0.016 | 0.654 ± 0.015 | 0.693 ± 0.016 | 0.654 ± 0.026 | 0.112 ± 0.006 |
| full_transformer_ssm | 0.709 ± 0.022 | 0.692 ± 0.018 | 0.626 ± 0.033 | 0.661 ± 0.050 | 0.583 ± 0.048 | 0.117 ± 0.003 |

## 4. Handoff outage - cost-tuned threshold (validation-tuned)

Reactive recovery = 100 ms detect + 50 ms switch; false alarm = 10 ms. Because a false alarm is cheap relative to a missed event, **this metric saturates (~85-95 %) for any predictor with high recall and cannot rank methods**; use section 5.

| Strategy | split | events | success | missed | false alarms | reduction % [95% CI over sequences] |
|---|---|---|---|---|---|---|
| reactive (never predicts) | test_A | 48 | 0 | 48 | 0 | 0.0 [0.0, 0.0] |
| reactive (never predicts) | test_B | 44 | 0 | 44 | 0 | 0.0 [0.0, 0.0] |
| reactive (never predicts) | test_w09 | 48 | 0 | 48 | 0 | 0.0 [0.0, 0.0] |
| classical power-drop rule | test_A | 48 | 14 | 0 | 62 | 65.0 [55.3, 71.5] |
| classical power-drop rule | test_B | 44 | 9 | 1 | 53 | 57.6 [54.1, 61.0] |
| classical power-drop rule | test_w09 | 48 | 14 | 0 | 62 | 65.0 [55.3, 71.5] |
| geometry rule (raw MC prob, no learning) | test_A | 48 | 45 | 3 | 64 | 84.9 [81.5, 88.8] |
| geometry rule (raw MC prob, no learning) | test_B | 44 | 43 | 1 | 70 | 87.0 [83.3, 90.5] |
| geometry rule (raw MC prob, no learning) | test_w09 | 48 | 45 | 3 | 53 | 86.4 [78.6, 92.5] |
| oracle (upper bound) | test_A | 48 | 48 | 0 | 0 | 100.0 [100.0, 100.0] |
| oracle (upper bound) | test_B | 44 | 43 | 1 | 0 | 97.7 [93.2, 100.0] |
| oracle (upper bound) | test_w09 | 48 | 48 | 0 | 0 | 100.0 [100.0, 100.0] |
| power_gru (2018-style wireless-only) | test_A | 48 | 41 | 7 | 175 | 61.1 [48.9, 72.4] |
| power_gru (2018-style wireless-only) | test_B | 44 | 31 | 13 | 155 | 47.3 [31.9, 57.9] |
| power_gru (2018-style wireless-only) | test_w09 | 48 | 41 | 7 | 175 | 61.1 [48.9, 72.4] |
| pixel_gru (black-box vision proxy) | test_A | 48 | 45 | 3 | 208 | 64.9 [56.0, 73.3] |
| pixel_gru (black-box vision proxy) | test_B | 44 | 38 | 6 | 208 | 54.5 [50.3, 59.5] |
| pixel_gru (black-box vision proxy) | test_w09 | 48 | 0 | 48 | 1 | -0.1 [-0.5, 0.0] |
| geom_cam_gru | test_A | 48 | 40 | 8 | 54 | 75.8 [71.2, 80.5] |
| geom_cam_gru | test_B | 44 | 35 | 9 | 59 | 70.4 [63.7, 76.2] |
| geom_cam_gru | test_w09 | 48 | 0 | 48 | 0 | 0.0 [0.0, 0.0] |
| full_concat_gru | test_A | 48 | 43 | 5 | 36 | 84.6 [74.7, 93.3] |
| full_concat_gru | test_B | 44 | 37 | 7 | 18 | 81.2 [71.1, 91.1] |
| full_concat_gru | test_w09 | 48 | 43 | 5 | 29 | 85.6 [81.2, 90.2] |
| full_gated_gru | test_A | 48 | 48 | 0 | 69 | 90.4 [88.1, 92.1] |
| full_gated_gru | test_B | 44 | 41 | 3 | 58 | 84.3 [78.8, 90.2] |
| full_gated_gru | test_w09 | 48 | 20 | 28 | 5 | 41.0 [31.3, 50.4] |
| full_transformer_gru | test_A | 48 | 43 | 5 | 47 | 83.1 [73.6, 92.2] |
| full_transformer_gru | test_B | 44 | 38 | 6 | 30 | 81.7 [77.6, 86.0] |
| full_transformer_gru | test_w09 | 48 | 30 | 18 | 17 | 60.1 [41.7, 77.4] |
| full_transformer_ssm | test_A | 48 | 44 | 4 | 34 | 86.9 [82.0, 91.6] |
| full_transformer_ssm | test_B | 44 | 35 | 9 | 24 | 75.7 [65.9, 87.2] |
| full_transformer_ssm | test_w09 | 48 | 24 | 24 | 9 | 48.7 [31.9, 63.9] |

## 5. Handoff operating points - success rate at a fixed false-alarm budget (threshold chosen on validation)

Success = handoff completed before the link dropped. Thresholds are tuned on only 5 validation sequences, so the *realised* false-alarm rate on test can differ from the budget; compare strategies at their realised FA/min. ⚠ = budget unattainable on validation (fallback threshold 1.0) or test FA/min > 2x budget.

| Strategy | budget FA/min | split | success rate | FA/min (test) | outage reduction % | |
|---|---|---|---|---|---|---|
| classical power-drop rule | 2.0 | test_A | 0.17 | 6.5 | 36.7 | ⚠ |
| classical power-drop rule | 2.0 | test_B | 0.07 | 6.2 | 32.8 | ⚠ |
| classical power-drop rule | 2.0 | test_w09 | 0.17 | 6.5 | 36.7 | ⚠ |
| classical power-drop rule | 6.0 | test_A | 0.17 | 6.5 | 36.7 | ⚠ |
| classical power-drop rule | 6.0 | test_B | 0.07 | 6.2 | 32.8 | ⚠ |
| classical power-drop rule | 6.0 | test_w09 | 0.17 | 6.5 | 36.7 | ⚠ |
| geometry rule (raw MC prob, no learning) | 2.0 | test_A | 0.83 | 9.5 | 78.1 | ⚠ |
| geometry rule (raw MC prob, no learning) | 2.0 | test_B | 0.77 | 10.5 | 70.7 | ⚠ |
| geometry rule (raw MC prob, no learning) | 2.0 | test_w09 | 0.69 | 7.0 | 64.9 | ⚠ |
| geometry rule (raw MC prob, no learning) | 6.0 | test_A | 0.83 | 9.5 | 78.1 | ⚠ |
| geometry rule (raw MC prob, no learning) | 6.0 | test_B | 0.77 | 10.5 | 70.7 | ⚠ |
| geometry rule (raw MC prob, no learning) | 6.0 | test_w09 | 0.69 | 7.0 | 64.9 | ⚠ |
| oracle (upper bound) | 2.0 | test_A | 1.00 | 0.0 | 100.0 |  |
| oracle (upper bound) | 2.0 | test_B | 0.98 | 0.0 | 97.7 |  |
| oracle (upper bound) | 2.0 | test_w09 | 1.00 | 0.0 | 100.0 |  |
| oracle (upper bound) | 6.0 | test_A | 1.00 | 0.0 | 100.0 |  |
| oracle (upper bound) | 6.0 | test_B | 0.98 | 0.0 | 97.7 |  |
| oracle (upper bound) | 6.0 | test_w09 | 1.00 | 0.0 | 100.0 |  |
| power_gru (2018-style wireless-only) | 2.0 | test_A | 0.17 | 3.0 | 15.0 |  |
| power_gru (2018-style wireless-only) | 2.0 | test_B | 0.02 | 3.5 | 0.2 |  |
| power_gru (2018-style wireless-only) | 2.0 | test_w09 | 0.17 | 3.0 | 15.0 |  |
| power_gru (2018-style wireless-only) | 6.0 | test_A | 0.31 | 6.8 | 27.5 |  |
| power_gru (2018-style wireless-only) | 6.0 | test_B | 0.07 | 7.0 | 2.6 |  |
| power_gru (2018-style wireless-only) | 6.0 | test_w09 | 0.31 | 6.8 | 27.5 |  |
| pixel_gru (black-box vision proxy) | 2.0 | test_A | 0.10 | 1.0 | 9.9 |  |
| pixel_gru (black-box vision proxy) | 2.0 | test_B | 0.09 | 0.2 | 9.0 |  |
| pixel_gru (black-box vision proxy) | 2.0 | test_w09 | 0.00 | 0.0 | 0.0 |  |
| pixel_gru (black-box vision proxy) | 6.0 | test_A | 0.23 | 4.5 | 20.4 |  |
| pixel_gru (black-box vision proxy) | 6.0 | test_B | 0.16 | 3.0 | 14.2 |  |
| pixel_gru (black-box vision proxy) | 6.0 | test_w09 | 0.00 | 0.0 | 0.0 |  |
| geom_cam_gru | 2.0 | test_A | 0.60 | 1.2 | 59.7 |  |
| geom_cam_gru | 2.0 | test_B | 0.45 | 2.0 | 44.6 |  |
| geom_cam_gru | 2.0 | test_w09 | 0.00 | 0.0 | 0.0 |  |
| geom_cam_gru | 6.0 | test_A | 0.79 | 5.5 | 76.1 |  |
| geom_cam_gru | 6.0 | test_B | 0.73 | 6.5 | 68.5 |  |
| geom_cam_gru | 6.0 | test_w09 | 0.00 | 0.0 | 0.0 |  |
| full_concat_gru | 2.0 | test_A | 0.46 | 1.2 | 45.1 |  |
| full_concat_gru | 2.0 | test_B | 0.23 | 0.8 | 22.4 |  |
| full_concat_gru | 2.0 | test_w09 | 0.42 | 0.5 | 41.4 |  |
| full_concat_gru | 6.0 | test_A | 0.81 | 6.2 | 77.8 |  |
| full_concat_gru | 6.0 | test_B | 0.61 | 2.0 | 59.8 |  |
| full_concat_gru | 6.0 | test_w09 | 0.73 | 4.8 | 70.3 |  |
| full_gated_gru | 2.0 | test_A | 0.71 | 1.8 | 69.9 |  |
| full_gated_gru | 2.0 | test_B | 0.55 | 0.2 | 54.0 |  |
| full_gated_gru | 2.0 | test_w09 | 0.00 | 0.0 | 0.0 |  |
| full_gated_gru | 6.0 | test_A | 0.90 | 5.0 | 86.8 |  |
| full_gated_gru | 6.0 | test_B | 0.75 | 1.5 | 73.9 |  |
| full_gated_gru | 6.0 | test_w09 | 0.00 | 0.0 | 0.0 |  |
| full_transformer_gru | 2.0 | test_A | 0.52 | 1.0 | 51.5 |  |
| full_transformer_gru | 2.0 | test_B | 0.48 | 0.5 | 47.0 |  |
| full_transformer_gru | 2.0 | test_w09 | 0.17 | 0.2 | 16.5 |  |
| full_transformer_gru | 6.0 | test_A | 0.79 | 6.8 | 75.4 |  |
| full_transformer_gru | 6.0 | test_B | 0.68 | 2.8 | 66.3 |  |
| full_transformer_gru | 6.0 | test_w09 | 0.56 | 0.5 | 56.0 |  |
| full_transformer_ssm | 2.0 | test_A | 0.75 | 2.0 | 73.9 |  |
| full_transformer_ssm | 2.0 | test_B | 0.61 | 0.8 | 60.6 |  |
| full_transformer_ssm | 2.0 | test_w09 | 0.15 | 0.0 | 14.6 |  |
| full_transformer_ssm | 6.0 | test_A | 0.85 | 5.5 | 82.4 |  |
| full_transformer_ssm | 6.0 | test_B | 0.75 | 3.0 | 73.0 |  |
| full_transformer_ssm | 6.0 | test_w09 | 0.38 | 0.5 | 37.2 |  |

## 6. Sensitivity to the cost of a false alarm (60 ms instead of 10 ms, threshold re-tuned)

| Strategy | success | missed | false alarms | reduction % [CI] |
|---|---|---|---|---|
| classical power-drop rule | 9/48 | 3 | 31 | 17.9 [0.3, 32.4] |
| pixel_gru (black-box vision proxy) | 7/48 | 41 | 10 | 6.3 [2.6, 9.8] |
| full_transformer_gru | 43/48 | 5 | 47 | 50.4 [31.9, 65.0] |

## 7. World-frame position error vs exact ground truth (m, median; p90 is inflated by clutter-spawned tracks)

| Split | camera | radar | lidar | fused |
|---|---|---|---|---|
| test_A | 0.38 (p90 1.49) | 0.13 (p90 3.34) | 0.04 (p90 3.76) | 0.09 (p90 4.23) |
| test_B | 0.44 (p90 1.45) | 0.14 (p90 5.53) | 0.04 (p90 5.07) | 0.09 (p90 7.01) |
| test_w05 | 0.37 (p90 1.49) | 0.14 (p90 3.53) | 0.04 (p90 3.85) | 0.10 (p90 4.43) |
| test_w09 | no tracks (camera blind) | 0.13 (p90 2.95) | 0.04 (p90 3.54) | 0.06 (p90 4.41) |
