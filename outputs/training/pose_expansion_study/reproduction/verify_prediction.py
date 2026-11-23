"""Exercise public RGB prediction on the first independently held-out new pose."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("project", "dataset", "run"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    report = json.loads((args.run / "training.json").read_text())
    manifest = json.loads((args.dataset / "manifest.json").read_text())
    pose = next(name for name in report["splits"]["test"] if manifest["pose_files"][name]["origin"] == "expanded")
    assert pose not in report["training_pose_ids"]
    camera_ids = report["test_triplets"][0]
    table = {row["id"]: row for row in json.loads((args.dataset / "cameras.json").read_text())}
    case = args.run / "demo/input"
    (case / "images").mkdir(parents=True, exist_ok=True)
    for name in camera_ids:
        shutil.copy2(args.dataset / "views" / pose / f"{name}.png", case / "images" / f"{name}.png")
    (case / "cameras.json").write_text(json.dumps([table[name] for name in camera_ids], indent=2), encoding="utf-8")
    weights = args.run / "rgb/weights.pt"
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(args.project / "code") + os.pathsep + environment.get("PYTHONPATH", "")
    subprocess.run([sys.executable, "-B", "-m", "azimuth.training.pose_train", "predict",
                    "--project", str(args.project), "--case", str(case), "--weights", str(weights),
                    "--output", str(args.run / "demo/reconstruction")], env=environment, check=True)
    with np.load(args.run / "predictions" / pose / "rgb/mesh.npz") as expected, np.load(args.run / "demo/reconstruction/mesh.npz") as actual:
        difference = float(np.linalg.norm(actual["vertices"] - expected["vertices"], axis=1).max())
        assert difference <= 1e-5 and np.array_equal(actual["faces"], expected["faces"])
    evidence = {"pose_id": pose, "camera_ids": camera_ids, "vertex_max_difference_m": difference,
                "face_topology_exact": True, "weights_sha256": sha256(weights.read_bytes()).hexdigest(),
                "reference_geometry": manifest["pose_files"][pose]["geometry"],
                "inputs": "three RGB images, their calibration, trained weights and neutral SMPL-X asset; no reference pose labels"}
    (args.run / "demo/verification.json").write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(evidence))


if __name__ == "__main__":
    main()
