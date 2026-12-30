# Phase 6: Leakage-Free Real-Data Split Definitions

* **Splitting Strategy:** Strict **scenario-level** holdout (`scenario22` excluded as duplicate of `scenario21`).
* **Supported Multi-Horizon Targets:** `y_0.5`, `y_1`, `y_2` (0.5 s, 1.0 s, 2.0 s). `0.1 s` is excluded because 8 of 11 timestamped scenarios have median sampling intervals `0.111–0.200 s > 0.1 s`; `s16` is excluded from time-horizon splits because it has no CSV timestamps.
* **Normalization:** Z-score mean/std computed strictly from `train` split rows where each modality's availability mask `== 1`.

## Bundle: `all_11_scenarios_sensor`

| Split | Scenarios | Episodes | Total Rows | Valid Labels | Blocked (1) | Power Avail | GPS Avail | 2D LiDAR Avail | Vision Avail | `y_0.5` Pos (Rate) | `y_1` Pos (Rate) | `y_2` Pos (Rate) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|
| train | [17, 18, 19, 25, 26, 29] | 25 | 608,549 | 608,549 | 16,604 | 1.000 | 1.000 | 0.425 | 0.244 | 17,385 (0.029) | 37,284 (0.063) | 72,779 (0.123) |
| val | [20, 28] | 5 | 128,078 | 121,495 | 3,427 | 1.000 | 1.000 | 0.498 | 1.000 | 3,199 (0.027) | 7,159 (0.061) | 14,027 (0.119) |
| test | [21, 24, 27] | 4 | 160,000 | 159,653 | 4,120 | 1.000 | 1.000 | 0.875 | 0.375 | 3,726 (0.024) | 8,288 (0.053) | 16,362 (0.105) |

## Bundle: `multimodal_6_scenarios`

| Split | Scenarios | Episodes | Total Rows | Valid Labels | Blocked (1) | Power Avail | GPS Avail | 2D LiDAR Avail | Vision Avail | `y_0.5` Pos (Rate) | `y_1` Pos (Rate) | `y_2` Pos (Rate) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|
| train | [17, 25] | 9 | 148,549 | 148,549 | 3,611 | 1.000 | 1.000 | 0.529 | 1.000 | 3,899 (0.027) | 8,421 (0.058) | 16,476 (0.114) |
| val | [20, 28] | 5 | 128,078 | 121,495 | 3,427 | 1.000 | 1.000 | 0.498 | 1.000 | 3,199 (0.027) | 7,159 (0.061) | 14,027 (0.119) |
| test | [21, 24] | 3 | 60,000 | 60,000 | 1,501 | 1.000 | 1.000 | 0.667 | 1.000 | 1,429 (0.024) | 3,155 (0.054) | 6,245 (0.107) |
