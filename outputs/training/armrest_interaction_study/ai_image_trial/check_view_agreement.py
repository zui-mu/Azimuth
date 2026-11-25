"""Estimate the image disagreement of manually marked body points under the original cameras."""
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def fit_point(cameras, pixels):
    p = np.stack([np.array(c["K"]) @ np.column_stack([c["R"], c["t"]]) for c in cameras])
    design = (pixels[:, :, None] * p[:, 2:3] - p[:, :2]).reshape(-1, 4)
    *_, vt = np.linalg.svd(design)
    xyz = vt[-1, :3] / vt[-1, 3]
    for _ in range(30):
        projected = p[:, :, :3] @ xyz + p[:, :, 3]
        if np.any(projected[:, 2] <= 0):
            raise ValueError("Point triangulates behind a camera")
        uv = projected[:, :2] / projected[:, 2:3]
        jac = (p[:, :2, :3] - uv[:, :, None] * p[:, 2:3, :3]) / projected[:, 2:, None]
        delta = np.linalg.lstsq(jac.reshape(-1, 3), (pixels - uv).reshape(-1), rcond=None)[0]
        xyz += delta
        if np.linalg.norm(delta) < 1e-9:
            break
    projected = p[:, :, :3] @ xyz + p[:, :, 3]
    return np.linalg.norm(projected[:, :2] / projected[:, 2:3] - pixels, axis=1)


def main():
    results = {}
    for case in read(HERE / "labels.json")["cases"]:
        cameras = read(HERE / "cases" / case["id"] / "views" / "cameras.json")
        points = case["points"]
        names = sorted({joint for image_points in points.values() for joint in image_points})
        per_joint = {}
        for name in names:
            visible = [c for c in cameras if name in points.get(c["id"], {})]
            if len(visible) >= 2:
                pixels = np.array([points[c["id"]][name] for c in visible], dtype=float)
                distances = fit_point(visible, pixels)
                per_joint[name] = {c["id"]: float(d) for c, d in zip(visible, distances, strict=True)}
        all_errors = [v for values in per_joint.values() for v in values.values()]
        results[case["id"]] = dict(mean_px=float(np.mean(all_errors)), max_px=max(all_errors),
                                   n=len(all_errors), joint_errors_px=per_joint)
    out = HERE / "results" / "view_agreement.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    for key, row in results.items():
        print(key, "mean/max reprojection residual", round(row["mean_px"], 2), round(row["max_px"], 2))


if __name__ == "__main__":
    main()
