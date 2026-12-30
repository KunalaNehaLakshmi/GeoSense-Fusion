from __future__ import annotations
from pathlib import Path
import shutil
import subprocess


def check_orbslam3_availability(executable_names: tuple[str, ...] = ("ORB_SLAM3", "mono_kitti", "rgbd_tum")) -> dict:
    """Verify whether an external ORB-SLAM3 C++ binary exists on PATH."""
    found = {name: shutil.which(name) for name in executable_names}
    any_found = any(v is not None for v in found.values())
    return {
        "installed": bool(any_found),
        "executables_checked": found,
        "required_external_deps": ["ORB-SLAM3 C++ binary", "ORBvoc.txt", "Pangolin", "OpenCV", "Eigen3", "DBoW2", "g2o", "calibrated settings.yaml"],
    }


class ORBSLAM3Adapter:
    """Subprocess adapter for a locally built ORB-SLAM3 executable.

    CLI arguments differ between ORB-SLAM3 builds. Supply an explicit command template
    with {vocabulary}, {settings}, {sequence}, and {trajectory} placeholders.
    This wrapper does not pretend to bundle ORB-SLAM3 or its vocabulary/calibration.
    """
    def __init__(self,command_template,vocabulary,settings,trajectory='artifacts/slam/trajectory.txt'):
        self.command_template=list(command_template); self.vocabulary=Path(vocabulary); self.settings=Path(settings); self.trajectory=Path(trajectory)
        if not self.vocabulary.exists(): raise FileNotFoundError(self.vocabulary)
        if not self.settings.exists(): raise FileNotFoundError(self.settings)
    def run(self,sequence):
        seq=Path(sequence)
        if not seq.exists(): raise FileNotFoundError(seq)
        self.trajectory.parent.mkdir(parents=True,exist_ok=True)
        cmd=[str(x).format(vocabulary=str(self.vocabulary),settings=str(self.settings),sequence=str(seq),trajectory=str(self.trajectory)) for x in self.command_template]
        completed=subprocess.run(cmd,capture_output=True,text=True,check=True)
        if not self.trajectory.exists(): raise RuntimeError('ORB-SLAM3 command completed but trajectory output was not created')
        return {'command':cmd,'trajectory':str(self.trajectory),'stdout':completed.stdout,'stderr':completed.stderr}
