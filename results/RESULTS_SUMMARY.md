# What the synthetic benchmark does and does not show (v0.4.1)

Numbers: `results/SYNTHETIC_BENCHMARK.md` / `synthetic_benchmark.json` (`scripts/run_benchmark.py`; 3 training seeds for key configs; 60 sequences; test splits = 6 sequences, ~42-50 blockage events each).
**All synthetic. Nothing here is a DeepSense6G result.** Two complete evaluation runs from the same checkpoints agree on all 528 AP values (max difference 0). Seed-to-seed std is 0.003-0.04 AP; treat differences below ~0.03-0.04 as noise.

## The four problems from v0.4: what happened

| Problem | v0.4 | v0.4.1 | Status |
|---|---|---|---|
| Camera geometry lost accuracy on an unseen mounting | camera-only AP 0.586 (A) -> 0.397 (B). B used *different scenes*; radar (mounting-independent) fell only 0.05, so the camera-specific loss was ~0.14 | **paired test (same scenes, only the mounting changes): 0.641 (A) -> 0.624 (B) -> 0.619 (E)**, i.e. -0.02. Camera best-track position error 0.156 / 0.161 / 0.167 m (v0.4: 0.38 / 0.49 m) | **Fixed in this simulator.** The fix is a bundle (quality features removed, 3 training mountings, class model, calibration); I did not ablate them one at a time. The earlier diagnostic showed removing the quality features alone moved B from 0.40 to 0.47. |
| "Fused position worse than LiDAR alone" | 0.09 vs 0.04 m | **Metric artifact + duplicate tracks.** Best-matching track per object: fused 0.022 m vs LiDAR 0.016 m. Tracks per true object 1.96 -> 1.37 (LiDAR 1.08) | **Mostly resolved.** ~1.4 tracks/object remain and fused is still ~6 mm worse than LiDAR. |
| No benefit from transformer fusion / SSM head | no win | still no win: concat 0.715 ± 0.021, gated 0.741 ± 0.003, transformer+GRU 0.716 ± 0.011, transformer+SSM 0.715 ± 0.039 (CNN-LSTM 0.707, 1 seed). SSM is 2.4x slower (2.4 vs 1.0 ms). **Information ceiling measured** (`results/ceiling.json`, test_A, 0.5 s): exact ground-truth state through the same features + GRU reaches **0.773 ± 0.006**, so headroom over the sensor-based models is only ~0.03-0.06 | **Explained, not fixable by architecture** within this feature design (8 Monte-Carlo risk features per modality, 10-frame window, cylinder blocker model). A richer representation (raw trajectories, point clouds, range-Doppler, images) could have a higher ceiling; I did not test that. |
| Gated fusion collapsed at weather 0.9 | 0.675 | **0.709 ± 0.006** (concat 0.690 ± 0.032, transformer 0.678, SSM 0.666) | **Fixed.** Not isolated which of health-flag availability, weather-0.9 training data, or outage training did it. |

## Other findings (all on synthetic data)
* Camera health flag (contrast >= 0.12) is identical across mountings (clear ≈ 0.30, weather 0.5 ≈ 0.15, weather 0.9 ≈ 0.09), so it carries no mounting identity; raw contrast/sharpness no longer feed any model.
* **Class estimate** (trained, balanced, track-voted): on held-out mountings pedestrian recall 0.83, vehicle 0.995, truck 0.75 (balanced 0.86); in-sample accuracy was 0.99 and would have been misleading (`results/calibration_heldout.json`). The v0.4 size rule was ~58 % accurate on matched camera measurements. 17 % of pedestrians and 25 % of trucks are still misclassified.
* **Covariance consistency (NEES, held-out, after calibration)**: radar median 1.38 and camera median 1.30 (ideal 1.39); LiDAR median 0.40 (stated covariance still ~3x too large). Mean NEES is 17-23 for camera/LiDAR: heavy tails, which the robust update down-weights.
* Wireless-only prediction is near chance (AP 0.148; positive rate ~0.12) because under a knife-edge model power gives essentially no advance warning. Pixel-box proxy (same UE input): 0.207.
* Camera blind (weather 0.9): camera-only at chance (0.108); full fusion 0.68-0.71. Every sensor failing once per sequence (`test_out`): fusion 0.50-0.57, camera-only 0.43.
* Removing camera + LiDAR at inference: concat 0.672, gated 0.681, transformer 0.634, SSM 0.613 — larger heads degrade more; concat is as robust as the rest.
* Handoff at a 6 false-alarm/min budget (seed 0 only): power-based rules success 0.17-0.23; fusion models 0.69-0.90 (A). The **unlearned geometry rule is competitive** (0.81 at 8.0 FA/min, budget unmet on validation); no learned variant is clearly better, and rankings among them flip between splits and runs. Cost-tuned outage reduction (86-91 % for every fusion variant, CIs overlap) cannot rank methods.

## Caveats you should carry into any report
* Synthetic generator; sim LiDAR/radar are simpler than real sensors; the MOG detector fails completely in fog.
* Calibration and the class model are fitted against simulator ground truth; on real data you need a surveyed / labelled calibration run (`docs/REAL_DATA_GUIDE.md`).
* Held-out mountings B and E come from the same synthetic camera family; "unseen mounting" is not "unseen sensor type".
* Handoff thresholds are tuned on 6 validation sequences; deterministic rules cannot meet the false-alarm budget on validation (flagged ⚠ in the report).
* v0.4 -> v0.4.1 is not apples-to-apples (`results/DELTA_v0.4_to_v0.4.1.md`); an earlier v0.4.1 run that re-trained one extra epoch on every resume gave SSM 0.682 instead of 0.715 — the resume quirk is fixed and tested, and it is a direct measure of how noisy these comparisons are.
* Likely explanation (consistent with the ceiling run, not proven) for a v0.4 puzzle: with the *true* class given to the camera pipeline, the raw (unlearned) camera risk score got worse (0.53 -> 0.41). Even with **exact** ground-truth state the unlearned Monte-Carlo score reaches only 0.487 AP at 0.5 s (0.614 at 1.0 s; learned GRU 0.773), so the raw score is a mismatched model (cylinder blocker vs the simulator's oriented boxes) and its AP is not a clean measure of state quality.
