# Phase 23 — Radar-Only Real-Data Blockage Training & Evaluation Report

**Runner Script:** [`scripts/phase23_radar_blockage.py`](../scripts/phase23_radar_blockage.py)  
**Machine Gate Status Output:** [`results/real_data/phase23/radar_blockage/radar_blockage_status.json`](../results/real_data/phase23/radar_blockage/radar_blockage_status.json)  
**Status:** **`Synthetic training tested`** (`4 passed in 15.86s` in isolated `tmp_path` smoke suite) | **`Real data loaded` / `Real data trained` / `Held-out evaluated`: `Blocked by missing data`**

---

## 1. Honest Execution Gate Summary (Strict Provenance Separation)

- **Real-Data Radar Blockage Training & Held-Out Evaluation (`Scenario 30` / `VABT`):** **NOT EXECUTED (`Blocked by missing data`)**.
  - `discover_radar_blockage_dataset([Path("data/raw")])` ran after all Phase 23 code fixes and returned:
    ```json
    {
      "status": "Blocked by missing data",
      "reason": "Official DeepSense6G Radar-aided blockage archive (`Scenario30_v2.zip` / `VABT.zip`) is absent locally and requires authenticated Sign-In on https://www.deepsense6g.net/radar-aided-blockage-prediction/.",
      "models_evaluated": {}
    }
    ```
- **Prohibited Substitutions Verified Clean:**
  - Scenarios `09` and `31–34` (`unit1_beam` / trajectory only) were **NOT** used as blockage labels.
  - Synthetic smoke-test metrics from `tests/test_radar_blockage_pipeline.py` (`tmp_path` `data_provenance="synthetic_smoke"`) were **NOT** written to `results/real_data/` or reported as real-data metrics.
- **Preserved Prior Models:** All Phase 21 (`results/real_data/advanced_research/`) and Phase 22 (`results/real_data/phase22/`) checkpoints and results remain completely untouched.

---

## 2. Verified Synthetic Training Smoke Run (Code Path Proof Only)

Inside isolated `pytest` `tmp_path` (`data_provenance="synthetic_smoke"`, `4`-scenario `VABT.zip` official schema, `epochs=1`, `seeds=(42,)`):
- **`radar_cnn_gru` (`Radar2DCNNEncoder + CNNGRUHead`)**: Executed 1 training epoch with training-only `compute_pos_weight` + `_masked_bce`, fitted validation Platt scaler & thresholds, saved atomic `.pt` checkpoint + SHA256 + `.npz` predictions, evaluated `Future-1`, `Future-5`, `Future-10` + per-scenario + event handoff, and passed `reload_max_abs_diff < 1e-6`.
- **`radar_cnn_tcn` (`Radar2DCNNEncoder + TCNHead`)**: Same full pass, `reload_max_abs_diff < 1e-6`.
- **`radar_transformer` (`RadarTransformerEncoder + TransformerTemporalHead`)**: Same full pass, `reload_max_abs_diff < 1e-6`.

---

## 3. Exact Execution Command Once Authenticated Archive Is Provided

Once signed in at `https://www.deepsense6g.net/radar-aided-blockage-prediction/` (or `/scenario-30/`) and `Scenario30_v2.zip` / `VABT.zip` is placed in `data\raw\`:

```powershell
.\.venv\Scripts\python.exe scripts/phase23_radar_blockage.py
```

By default this runs multi-seed (`seeds = (0, 1, 2)`, `epochs = 16`, `batch_size = 64`), generates `results/real_data/phase23/radar_blockage/split_manifest.json`, saves per-seed `.pt` checkpoints + `.npz` test predictions, checks `reload_max_abs_diff == 0.0`, and writes `radar_blockage_summary.json` covering combined & per-scenario `Future-1`, `Future-5`, `Future-10` (`PR-AUC`, `ROC-AUC`, `F1`, `Precision`, `Recall`, `ECE`) plus event-level handoff detection rate and `FA/min`.
