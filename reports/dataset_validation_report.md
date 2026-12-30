# Phase 4: Real Dataset Validation Report

**Unique Explicit-Blockage Scenarios Validated:** `12` (`[16, 17, 18, 19, 20, 21, 24, 25, 26, 27, 28, 29]`)
**Excluded Duplicate Scenario:** `scenario22` (duplicate of `scenario21` — excluded to prevent data leakage)
**Total Rows:** `906,454` | **Valid Rows:** `899,518` | **Invalid Rows:** `6,936`
**Label Distribution (Valid Labels):** `0 (clear) = 873,583` (`97.12%`), `1 (blocked) = 25,941` (`2.88%`)
**Contiguous Episodes Created:** `184`

## Per-Scenario Validation Summary

| Scenario | Source | Rows | Valid Rows | Invalid | Unblocked (0) | Blocked (1) | Missing Labels | Invalid Labels (`-1`) | Missing Power/NaN | Missing/Inv GPS | Missing LiDAR | Repaired `.npy->.mat` | Dup IDs | TS Issues | Episodes |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| s16 | extracted | 9,827 | 9,821 | 6 | 8,037 | 1,790 | 0 | 0 | 0/6 | 0 | 0 | 0 | 0 | 0 | 150 |
| s17 | zip | 70,000 | 70,000 | 0 | 68,551 | 1,449 | 0 | 0 | 0/0 | 0 | 0 | 0 | 0 | 0 | 4 |
| s18 | zip | 120,000 | 120,000 | 0 | 116,198 | 3,802 | 0 | 0 | 0/0 | 0 | 0 | 0 | 0 | 0 | 6 |
| s19 | zip | 160,000 | 160,000 | 0 | 155,379 | 4,621 | 0 | 0 | 0/0 | 0 | 0 | 0 | 0 | 0 | 8 |
| s20 | zip | 64,254 | 57,671 | 6,583 | 55,912 | 1,759 | 6,583 | 0 | 0/0 | 0 | 0 | 0 | 0 | 0 | 4 |
| s21 | extracted | 20,000 | 20,000 | 0 | 19,220 | 780 | 0 | 0 | 0/0 | 0 | 0 | 0 | 0 | 0 | 1 |
| s24 | extracted | 40,000 | 40,000 | 0 | 39,279 | 721 | 0 | 0 | 0/410 | 0 | 0 | 0 | 0 | 0 | 2 |
| s25 | zip | 78,549 | 78,549 | 0 | 76,387 | 2,162 | 0 | 0 | 0/277 | 0 | 0 | 0 | 0 | 0 | 5 |
| s26 | zip | 80,000 | 80,000 | 0 | 77,624 | 2,376 | 0 | 0 | 0/359 | 0 | 0 | 0 | 0 | 0 | 1 |
| s27 | zip | 100,000 | 99,653 | 347 | 97,034 | 2,619 | 0 | 347 | 0/329 | 0 | 0 | 0 | 0 | 0 | 1 |
| s28 | zip | 63,824 | 63,824 | 0 | 62,156 | 1,668 | 0 | 0 | 0/172 | 0 | 0 | 0 | 0 | 0 | 1 |
| s29 | zip | 100,000 | 100,000 | 0 | 97,806 | 2,194 | 0 | 0 | 0/312 | 0 | 0 | 100,000 | 0 | 0 | 1 |

## Modality Availability Across Validated Blockage Scenarios

- **RGB Camera (`rgb_ok`)**: Present in all 12 blockage scenarios (`16–21, 24–29`).
- **mmWave Power (`pwr_valid`)**: Scalar power in `s16`; 64-beam power vectors in `s17–21, s24–29`. NaN power files explicitly flagged (`pwr_valid=0`).
- **GPS (`gps_ok`)**: Present in `s17–21, s24–29`; absent in `s16` (`gps_ok=0`).
- **2D Polar LiDAR (`lid_ok`)**: Present in `s24–29` (`460x2` raw + `216x2` SCR `.mat` files); absent in `s16–21` (`lid_ok=0`).
- **Radar & 3D LiDAR**: Not available in any explicit-blockage scenario (present only in beam-prediction scenarios `s09` and `s31–34`).
