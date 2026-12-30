"""Phase 17: Execute all 12 GeoSense-Fusion notebooks in dependency order on kernel `geosense-fusion`."""
from __future__ import annotations
import json, subprocess, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from geosense.checkpointing import atomic_write_json

NOTEBOOKS = [
    ("00_environment.ipynb", "Executed"),
    ("01_dataset_audit.ipynb", "Executed"),
    ("02_eda_labels.ipynb", "Executed"),
    ("03_baselines.ipynb", "Executed"),
    ("04_detection_tracking.ipynb", "Executed"),
    ("05_camera_geometry.ipynb", "Gated_Missing_Calibration"),
    ("06_3d_reconstruction.ipynb", "Gated_Missing_Calibration"),
    ("07_los_risk_features.ipynb", "Executed"),
    ("08_temporal_fusion.ipynb", "Executed"),
    ("09_evaluation_handoff.ipynb", "Executed"),
    ("10_final_results.ipynb", "Executed"),
    ("11_end_to_end_synthetic.ipynb", "Executed_Isolated_Synthetic"),
]


def main():
    nb_dir = Path("notebooks")
    out_dir = Path("results/real_data/executed_notebooks")
    out_dir.mkdir(parents=True, exist_ok=True)
    py_exe = str(Path(sys.executable))

    statuses = []
    for name, expected_mode in NOTEBOOKS:
        src = nb_dir / name
        dst = out_dir / name
        t0 = time.perf_counter()
        cmd = [
            py_exe, "-m", "jupyter", "nbconvert",
            "--to", "notebook", "--execute",
            "--ExecutePreprocessor.timeout=300",
            "--ExecutePreprocessor.kernel_name=geosense-fusion",
            "--output", str(dst.resolve()),
            str(src.resolve()),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        elapsed = round(time.perf_counter() - t0, 2)
        ok = (proc.returncode == 0 and dst.exists())
        rec = {
            "notebook": name,
            "mode": expected_mode,
            "passed": ok,
            "returncode": proc.returncode,
            "elapsed_s": elapsed,
            "output_path": str(dst),
            "stderr_tail": proc.stderr.strip().splitlines()[-3:] if not ok else [],
        }
        statuses.append(rec)
        print(f"[NB] {name:32s} | passed={str(ok):5s} | mode={expected_mode:26s} | {elapsed:5.1f}s", flush=True)
        if not ok:
            print("  STDERR:", proc.stderr[-500:], flush=True)

    atomic_write_json({"notebooks": statuses, "all_passed": all(s["passed"] for s in statuses)}, "results/real_data/notebook_execution_status.json")
    if not all(s["passed"] for s in statuses):
        sys.exit(1)


if __name__ == "__main__":
    main()
