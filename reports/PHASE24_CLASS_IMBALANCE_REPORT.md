# Phase 24 Class Imbalance Investigation Report

## 1. Exact Per-Split & Per-Horizon Imbalance Ratios
Measured on non-blocked evaluation windows (`blocked == 0`) in `results/real_data/phase24/phase24_diagnostics.json`:

| Dataset Split Track | Subset | `y_0.5` Pos% (`exact_pw`) | `y_1` Pos% (`exact_pw`) | `y_2` Pos% (`exact_pw`) |
| :--- | :--- | :---: | :---: | :---: |
| **`MM6_v2`** (`[17,25]/[20,28]/[21,24]`) | Train (`144,906` rows) | 2.691% (**36.16**) | 5.813% (**16.20**) | 11.379% (**7.79**) |
| **`MM6_v2`** | Val (`118,052` rows) | 2.710% (35.90) | 6.065% (15.49) | 11.887% (7.41) |
| **`MM6_v2`** | Test (`58,491` rows) | 2.443% (39.93) | 5.395% (17.54) | 10.683% (8.36) |
| **`ALL11`** (`[17..29]`) | Train (`591,860` rows) | 2.937% (**33.04**) | 6.300% (**14.87**) | 12.303% (**7.13**) |
| **`ALL11`** | Test (`155,504` rows) | 2.396% (40.73) | 5.331% (17.76) | 10.529% (8.50) |
| **`LiDAR2D`** (`[25,26,29]/[28]/[24,27]`) | Train (`44,042` rows) | 2.098% (**46.66**) | 4.671% (**20.41**) | 9.198% (**9.87**) |
| **`LiDAR2D`** | Test (`29,409` rows) | 1.982% (49.44) | 4.390% (21.78) | 8.691% (10.51) |

## 2. Controlled Imbalance Sweep (`MM6 Gated-TCN d=48`, Seed 0)
All hyperparameters, splits, Platt calibration, and Val-only F1/handoff threshold selection were held constant (`scripts/phase24_exp1_2_diversity_imbalance.py`):

| Variant | Train `pos_weight` (`0.5s, 1s, 2s`) | Val `y_1` PR-AUC | Test `y_1` PR-AUC | ROC-AUC | P | R | F1 | ECE | Handoff `FA/min` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `imb_pw_10` | `[10.0, 10.0, 10.0]` | 0.6397 | 0.7260 | 0.9062 | 0.7890 | 0.6390 | 0.7061 | 0.0099 | 5.51 |
| `imb_pw_20_base` | `[20.0, 16.21, 7.79]` | 0.6406 | 0.7162 | **0.9086** | 0.7182 | 0.6593 | 0.6875 | 0.0125 | 3.91 |
| `imb_pw_30` | `[30.0, 16.21, 7.79]` | 0.6434 | 0.7183 | 0.9002 | 0.6697 | **0.6929** | 0.6811 | 0.0153 | 4.58 |
| `imb_pw_35` | `[35.0, 16.21, 7.79]` | 0.6478 | 0.7077 | 0.8957 | 0.6826 | 0.6802 | 0.6814 | 0.0140 | 5.04 |
| `imb_pw_exact` | `[36.18, 16.21, 7.79]` | 0.6465 | 0.7102 | 0.8976 | 0.6852 | 0.6824 | 0.6838 | 0.0153 | 4.39 |
| `imb_focal_0.5` | `[20.0, 16.21, 7.79]` + `gamma=0.5` | 0.6361 | 0.7290 | **0.9111** | 0.7203 | 0.6834 | 0.7014 | 0.0141 | 4.99 |
| `imb_focal_1.5` | `[20.0, 16.21, 7.79]` + `gamma=1.5` | 0.6459 | 0.6944 | 0.8935 | 0.7275 | 0.6263 | 0.6731 | 0.0113 | 4.78 |
| `imb_focal_2.0` | `[20.0, 16.21, 7.79]` + `gamma=2.0` | 0.6527 | 0.6979 | 0.8908 | 0.7732 | 0.6095 | 0.6817 | 0.0118 | 4.54 |
| **`imb_bal_sampler_25`** | **`[1.0, 1.0, 1.0]` (`pos_frac=0.25`)** | **0.6535** | **0.7370** | 0.8937 | **0.8008** | 0.6422 | **0.7128** | **0.0095** | **2.46** |
| `imb_hard_neg_30` | `[20.0, 16.21, 7.79]` (`top30% neg`) | 0.6397 | 0.7488 | 0.8969 | 0.8125 | 0.6659 | 0.7319 | 0.0114 | 2.37 |

## 3. Conclusions & Selected Winner
1. **Validation Winner (`imb_bal_sampler_25`):** `ClassBalancedBatchSampler(pos_frac=0.25)` with unit loss weight `[1, 1, 1]` achieved the **highest Validation `y_1` PR-AUC (`0.6535`)**, improved **Test `y_1` PR-AUC (`0.7162 -> 0.7370`)**, improved **F1 (`0.6875 -> 0.7128`)** & **ECE (`0.0125 -> 0.0095`)**, and cut false alarms by **37.1%** (`3.91 -> 2.46 FA/min`). Replacing extreme loss-weight scaling (`20–36x` gradient spikes) with balanced gradient frequency per batch produces cleaner decision boundaries and sharper calibration.
2. **Why `exact` / `pw=35` failed to improve Test:** High `pos_weight` (`35–36x`) slightly lifted Validation `y_1` (`0.6465–0.6478`) while shifting logits toward false positives (`FA/min` increased to `4.39–5.04`, Test PR-AUC dropped to `0.7077–0.7102`).
3. **Hard-Negative Mining (`imb_hard_neg_30`):** Delivered strong Test precision/F1 (`0.8125`/`0.7319`, `2.37 FA/min`), but scored `0.6397` on Validation (`< 0.6406`), so it was **not** selected under our strict Validation-only rule.
4. **Vectorized Sampler Bug Fixed:** Initial `np.random.Generator.choice(neg_idx, replace=False)` allocated `O(N)` permutations per batch (`>3 min`); replaced in `ClassBalancedBatchSampler` (`src/geosense/models/phase24_models.py`) with `O(B)` uniform `rng.integers`, verified by unit test.
