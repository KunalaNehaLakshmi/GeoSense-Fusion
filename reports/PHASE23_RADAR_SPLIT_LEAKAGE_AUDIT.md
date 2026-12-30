# Phase 23 — Radar Split Isolation & Leakage Prevention Audit

**Split Engine:** `build_radar_splits_and_manifest()` in [`src/geosense/data/radar_blockage.py`](../src/geosense/data/radar_blockage.py)  
**Automated Leakage Tests:** [`tests/test_radar_blockage_pipeline.py`](../tests/test_radar_blockage_pipeline.py)  
**Status:** **Implemented** & **Unit tested** (Scenario-separated AND single-sequence pre/post 10-step purged splitting)

---

## 1. Three-Tier Zero-Leakage Split Hierarchy

To prevent temporal autocorrelation or `Future-10` target lookahead leakage from inflating evaluation metrics:

1. **Tier 1 — Scenario-Separated (`strategy = "scenario_separated"`, when `len(unique(scenario_ids)) >= 3`):**
   - Assigns entire scenarios deterministically to Train (`~65%`), Validation (`~15%`), and Test (`~20%`, min `1` Val and `1` Test scenario).
   - Zero scenarios, zero frames, and zero future target intervals overlap across splits regardless of colliding `seq_index` numbers (`seq_index = 1` in different scenarios).
2. **Tier 2 — Sequence-Separated (`strategy = "sequence_separated"`, when `< 3` scenarios but `>= 5` unique `(scenario_id, seq_index)` recordings):**
   - Keys strictly on `(scenario_id, seq_index)` pairs rather than bare `seq_index`, keeping entire recordings intact inside one split.
3. **Tier 3 — Chronological Purged Split (`strategy = "chronological_purged_gap"`, single continuous recording such as Scenario 30 if unsegmented):**
   - Sets `purge_gap = max(horizon_max, seq_len)` (`= 10` samples for `seq_len = 8`, `Future-10`).
   - At boundary `b1` (`Train | Val`) and `b2` (`Val | Test`), **purges BOTH the final `10` samples BEFORE the boundary (`[b - 10, b - 1]`) AND the first `10` samples AFTER the boundary (`[b, b + 9]`)** (`>= 40` purged boundary samples total).
   - **Why both sides are mandatory:**
     - Purging the **last `10` samples before `b`** guarantees no Training `Future-10` target (`blockage[t+1..t+10]`) touches any observation in Validation, and no Validation `Future-10` target touches Test.
     - Purging the **first `10` samples after `b`** guarantees no Validation `(x_1..x_8)` window shares radar frames with Training, and no Test `(x_1..x_8)` window shares frames with Validation.

---

## 2. Programmatic Overlap Verification & Split Manifest Schema

Before returning masks, `build_radar_splits_and_manifest()` verifies `leakage_checks.zero_leakage_verified == True`:
- `input_frame_overlap`: `{"train_val": 0, "train_test": 0, "val_test": 0}`
- `future_target_overlap`: `{"train_future_vs_val_inputs": 0, "train_future_vs_test_inputs": 0, "val_future_vs_test_inputs": 0}`

And writes `split_manifest.json` alongside every run recording exact `strategy`, `purge_gap_samples`, `purged_boundary_samples`, `scenario_ids`, `seq_ids`, `sample_idx_range`, `csv_row_range`, `frame_idx_range`, and sample index lists per split.

### Verified Automated Test Evidence
- `test_official_multi_scenario_vabt_zip_discovery_and_splits`: Verified `scenario_separated` assignment across `4` scenarios (`set(train_sids).isdisjoint(val_sids)`, `isdisjoint(test_sids)`, `zero_leakage_verified == True`).
- `test_raw_current_format_invalid_labels_and_chronological_purged_split`: Verified `chronological_purged_gap` on a `150`-frame continuous sequence (`purged_boundary_samples >= 40`, all 6 input/future overlap counters `== 0`).
