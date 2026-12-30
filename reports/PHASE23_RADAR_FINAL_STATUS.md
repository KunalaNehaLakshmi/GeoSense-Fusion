# Phase 23 — Radar Blockage Pipeline Final Status Matrix

**Deliverable Set (`5 / 5` Complete):**  
1. [`PHASE23_RADAR_CODE_CORRECTIONS.md`](PHASE23_RADAR_CODE_CORRECTIONS.md)  
2. [`PHASE23_RADAR_DATASET_VALIDATION.md`](PHASE23_RADAR_DATASET_VALIDATION.md)  
3. [`PHASE23_RADAR_SPLIT_LEAKAGE_AUDIT.md`](PHASE23_RADAR_SPLIT_LEAKAGE_AUDIT.md)  
4. [`PHASE23_RADAR_REAL_TRAINING_REPORT.md`](PHASE23_RADAR_REAL_TRAINING_REPORT.md)  
5. [`PHASE23_RADAR_FINAL_STATUS.md`](PHASE23_RADAR_FINAL_STATUS.md)

**Automated Test Verification (After Final Code Edit):** `.\.venv\Scripts\python.exe -m pytest -q` -> **`80 passed, 5 warnings in 52.96s`** (`4` tests in [`tests/test_radar_blockage_pipeline.py`](../tests/test_radar_blockage_pipeline.py) + `76` existing Phase 1–22 tests).

---

## Granular Phase 23 Status Classification *(Separated Explicitly)*

| Component / Capability | Implemented | Unit tested | Synthetic training tested | Real data loaded | Real data trained | Held-out evaluated | Blocked by missing data | Exact Technical Proof / Blocker |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|---|
| **`_masked_bce(..., pos_weight)` + `compute_pos_weight`** | **Yes** | **Yes** | **Yes** | N/A | N/A | N/A | No | Fixed missing `pos_weight` crash; safely handles `NaN`, all-`0`, all-`1`, extreme imbalance (`clip <= 20.0`). |
| **Multi-Scenario VABT Discovery (`discover_radar_blockage_dataset`)** | **Yes** | **Yes** | **Yes** | Checked (`0` found) | No | No | **Yes** *(archive absent)* | Collects ALL matching scenario subdirs; real `Scenario30_v2.zip` / `VABT.zip` absent from disk & `/login`-gated. |
| **Multi-Scenario Alignment (`x_1..x_8`, `blockage_1..10` + `-1` check)** | **Yes** | **Yes** | **Yes** | No | No | No | **Yes** *(archive absent)* | Rejects out-of-range/duplicate `x_i`; parses `Future-1/5/10` directly without double-shifting; `-1` -> `NaN` verified. |
| **Scenario-Separated & Pre/Post 10-Step Purged Splitting** | **Yes** | **Yes** | **Yes** | No | No | No | No | Enforces disjoint scenario/seq splits & `>= 10`-sample pre/post boundary purge (`zero_leakage_verified`). |
| **Memory-Mapped Per-Frame Cache + `RadarWindowDataset`** | **Yes** | **Yes** | **Yes** | N/A | N/A | N/A | No | Budget `343.734 MB` for `14,666` frames (`vs 5,475 MB` eager), `24.0 MB` GPU mini-batch (`RTX 4050` safe). |
| **Seed Control + Multi-Seed + Atomic Checkpoint / Reload** | **Yes** | **Yes** | **Yes** | No | No | No | **Yes** *(archive absent)* | Seeds PRNGs before each model; verifies `reload_max_abs_diff == 0.0` on `cnn_gru`, `cnn_tcn`, `transformer`. |
| **Supervised Real Radar Blockage Prediction (`Scenario 30`)** | **Yes** | **Yes** | **Yes** | **No** | **No** | **No** | **Yes** | **Blocked solely by `/login`-gated `Scenario30_v2.zip` download.** Zero synthetic claims made. |
| **Local Phase 21/22 Models (`2D LiDAR BEV`, `MM6`, `Beam-8 Aux`)** | **Yes** | **Yes** | — | **Yes** | **Yes** | **Yes** | No | Preserved completely intact (`76` pre-existing tests passing, all Phase 21/22 checkpoints untouched). |
