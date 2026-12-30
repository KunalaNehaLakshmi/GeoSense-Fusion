# What the synthetic benchmark does and does not show (v0.4.0)

Source of numbers: `results/SYNTHETIC_BENCHMARK.md` / `synthetic_benchmark.json`, produced by `scripts/run_benchmark.py` (3 seeds for key configs; 47 sequences; test splits = 6 sequences, ~44-48 blockage events each).
**All synthetic. Nothing here is a DeepSense6G result.** AP differences below ~0.03 are within seed/test-set noise.

## Findings that the data support
| Finding | Evidence (AP @0.5 s unless noted) |
|---|---|
| With a physical knife-edge power model, received power gives essentially no advance warning, so a wireless-only predictor is near chance | power GRU 0.13 (positive rate is ~0.12) |
| Calibrated camera geometry carries real predictive signal; uncalibrated pixel-box features (given the same UE position) carry little | camera geometry 0.586 ± 0.022 vs pixel proxy 0.210 ± 0.009 |
| Radar and LiDAR geometry are each as good as or better than camera geometry here (sim LiDAR is unrealistically clean) | 0.607 / 0.631 |
| Fusing all sensors helps | concat 0.728 ± 0.021 |
| When the camera pipeline is blind (weather 0.9) camera-only collapses to chance, fusion keeps working | camera geometry 0.117 vs concat 0.719 |
| Removing radar hurts most; removing all geometry returns to chance | concat 0.728 -> 0.679 (no radar); 0.115 (power + GPS only) |
| At matched false-alarm rates learned geometry models beat power-only by a wide margin (handoff success, test_A) | ~0.8-0.9 at ~5-6 FA/min vs 0.17-0.31 for power-based rules |

## Findings that contradict the original plan (reported as they came out)
* **The masked-transformer fusion and the SSM head did not beat concat + GRU.** AP 0.707 / 0.709 vs 0.728 (within noise), and under radar removal the SSM is the worst (0.626 vs 0.679). The SSM head is about 2x slower than the GRU (1.8 vs 0.8 ms, batch 1, CPU). Modality-dropout *training* probably provides most of the missing-modality robustness; the fusion architecture adds nothing measurable here.
* **Gated fusion is fragile out of distribution**: at weather 0.9 its cost-tuned handoff success is 20/48 (concat 43/48).
* **Camera geometry transferred only partly to an unseen camera pose**: 0.586 -> 0.397. I did not investigate why (candidates: smaller apparent objects at the new focal length/height hurting the detector, bias terms in the contact-point model). The fused model held up (0.70) because radar/LiDAR do not depend on the camera.
* **The fused position estimate (median 0.09 m) is worse than LiDAR alone (0.04 m)** in the simulator: the EKF treats the camera's systematic contact-point bias as zero-mean noise.

## Caveats on the handoff evaluation
* The cost-tuned table saturates and cannot rank methods (false alarms are cheap by construction); at a 60 ms false-alarm cost the reduction for the transformer model falls from 83 % to 50 %.
* False-alarm-budget thresholds are tuned on only 5 validation sequences; realised test false-alarm rates differ from the budget (rows flagged ⚠). The deterministic rules (power-drop, raw geometry) could not meet the budget on validation at all.
* Handoff comparisons use training seed 0 only.
* The raw geometry rule (no learning) is competitive on robustness (success 0.69 at weather 0.9) but pays ~9.5 false alarms/min on clean data; the learned gated model reaches 0.90 success at 5.0 FA/min on clean data.

## What would be needed before any of this says something about the real world
Run on actual DeepSense6G sequences with their real calibration and labels; replace the MOG detector with a trained detector; reproduce the published image-CNN baseline on the same split; use more sequences and report intervals. See `docs/REAL_DATA_GUIDE.md`.
