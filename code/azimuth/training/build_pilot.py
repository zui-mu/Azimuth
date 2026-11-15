"""Build a grouped reliability dataset from the rendered pilot cases."""
import argparse
from collections import Counter
from math import hypot
from pathlib import Path

import numpy as np

from ..case import load_cameras, read_json, write_json
from ..detect import JOINT_NAMES, detect_case
from .reliability import FEATURE_NAMES, feature_rows, split_poses


def build_cases(cases_root, model_path, output, relative_tolerance, seed):
    cases = sorted(path for path in cases_root.glob("pilot_*")
                   if (path / "reference" / "points.json").is_file())
    split = split_poses([case.name for case in cases], seed)
    roles = {case_id: role for role, ids in split.items() for case_id in ids}
    rows = []
    all_cases = {}
    counts = Counter()
    for case in cases:
        cameras = load_cameras(case)
        observations = detect_case(case, model_path)
        reference = read_json(case / "reference" / "points.json")
        actual = reference["pixels"]
        all_cases[case.name] = observations
        for joint in JOINT_NAMES:
            features = feature_rows(cameras, observations["views"], joint)
            for camera in cameras:
                if camera.id not in features:
                    counts["missing_features"] += 1
                    continue
                point = observations["views"][camera.id][joint]["pixel"]
                pixel_error = float(np.linalg.norm(np.asarray(point) - actual[camera.id][joint]))
                label = int(pixel_error <= relative_tolerance * hypot(camera.width, camera.height))
                rows.append({
                    "pose_id": case.name, "split": roles[case.name], "camera_id": camera.id,
                    "joint": joint, "label": label, "pixel_error": pixel_error,
                    "features": features[camera.id],
                })
                counts[f"{roles[case.name]}_class_{label}"] += 1
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "observations.json", all_cases)
    write_json(output / "features.json", {"feature_names": list(FEATURE_NAMES), "rows": rows})
    summary = {"pose_count": len(cases), "scored_observations": len(rows), "counts": dict(counts),
               "split": split, "seed": seed, "relative_tolerance": relative_tolerance,
               "label_reference": "distance to Blender's projected SMPL-X joint center"}
    write_json(output / "manifest.json", summary)
    return summary


def main():
    import json

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--relative-tolerance", type=float, default=0.0075)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    if not 0 < args.relative_tolerance < 1:
        parser.error("--relative-tolerance must be in (0,1)")
    print(json.dumps(build_cases(args.cases, args.model, args.output,
                                 args.relative_tolerance, args.seed), indent=2))


if __name__ == "__main__":
    main()

