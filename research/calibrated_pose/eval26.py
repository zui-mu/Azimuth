"""Stage 2: 26-pose paired A/B scorecard for the calibrated-observation study.

Arm A is the sealed baseline (image-only G1 plus the contour stage). Arm B
changes only the pair-consensus tie-break. Both arms share the observation
contract, the same cameras, the same scoring joints and the same contour masks.
No training happens here.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
for _p in (ROOT / "code", ROOT / "research"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from PIL import Image  # noqa: E402

from azimuth.body import BodyModel, load_pose  # noqa: E402
from azimuth.fit import optimize  # noqa: E402
from azimuth.geometry import reconstruct_joint  # noqa: E402
from azimuth.silhouette import SilhouetteFitter  # noqa: E402
from calibrated_pose.candidate_b import triangulate_point_b  # noqa: E402
from calibrated_pose.contract import ObservationContract  # noqa: E402
from video_guided_pose.assets.roundtrip import forward  # noqa: E402
from video_guided_pose.dataset.l5_contract import surface_regions  # noqa: E402
from video_guided_pose.geometry.coarse import (  # noqa: E402
    INNER_PX,
    MIN_PARALLAX_DEG,
    initial_pose,
    triangulate,
)
from video_guided_pose.observations.keypoints import (  # noqa: E402
    JOINT_IDS,
    POINT_NAMES,
    load_observations,
)

ROSTER = ROOT / "outputs/local_audit/l5-launch-acceptance-20261206T174212Z/roster/dataset.json"
RUN = ROOT / "outputs/training/agent_runs/l5-three-view-wholebody-20261207T061238Z/runtime"
KNOWN_BAD = {
    "manual_table_numbered_03": ["right_shoulder"],
    "bench_top_point": ["left_hip", "right_hip"],
    "manual_chair_numbered_03": ["right_hip"],
}


def sha256(path):
    import hashlib

    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_roster():
    return json.loads(ROSTER.read_text(encoding="utf-8"))["public_cases"]


def load_runtime(case_dir: Path):
    return json.loads((case_dir / "runtime.json").read_text(encoding="utf-8"))


def load_masks(case_dir: Path, cameras, quality):
    masks = {}
    for camera in cameras:
        entry = quality.get(camera.id)
        if not entry or not entry.get("included"):
            continue
        path = case_dir / "masks" / f"{camera.id}.png"
        if not path.exists():
            continue
        masks[camera.id] = np.asarray(Image.open(path).convert("L")) > 0
    return masks


def triangulate_arm(contract, arm):
    weights = contract.final_reliability
    valid = contract.effective_valid()
    if arm == "A":
        return triangulate(list(contract.cameras), contract.uv_px, weights, valid)
    return {name: triangulate_point_b(list(contract.cameras), contract.uv_px[:, index],
                                     weights[:, index], valid[:, index],
                                     min_parallax_deg=MIN_PARALLAX_DEG,
                                     max_error_px=INNER_PX)
            for index, name in enumerate(POINT_NAMES)}


def fit_image_only(body, contract, results):
    q, t = initial_pose(body, results)
    if q is None:
        return None, None
    targets = contract.fitting_targets(results)
    pose, transl = optimize(body, targets, torch.from_numpy(q), torch.from_numpy(t),
                            mode="image_only")
    return pose.numpy(), transl.numpy()


def run_contour(body, cameras, masks, cad, contract, results, q, t):
    if not masks:
        return q, t, {"status": "no_masks"}
    fitter = SilhouetteFitter([c for c in cameras if c.id in masks], masks, body.faces, cad_mesh=cad)
    targets = contract.fitting_targets(results)
    trace = []
    fitted, shift = optimize(body, targets, torch.from_numpy(q), torch.from_numpy(t),
                             silhouette=fitter, silhouette_weight=1.0,
                             silhouette_only=True, silhouette_trace=trace)
    return fitted.numpy(), shift.numpy(), {"status": "fit", "trace": trace}


def score(joints, truth):
    """Report absolute and root-relative errors in millimetres."""
    import numpy as _np

    joints = _np.asarray(joints, dtype=float)
    truth_joints = _np.asarray(truth["joints"], dtype=float)
    delta = (joints - truth_joints) * 1000.0
    errors = _np.linalg.norm(delta, axis=1)
    root_relative = _np.linalg.norm(delta - delta[0], axis=1)
    return {
        "pelvis_mm": float(errors[0]),
        "joints21_mm": float(errors[1:22].mean()),
        "joints21_root_relative_mm": float(root_relative[1:22].mean()),
        "mpjpe12_mm": float(errors[JOINT_IDS].mean()),
        "mpjpe55_mm": float(errors.mean()),
        "max_joint_mm": float(errors.max()),
    }


def observation_layer(results, truth):
    truth_joints = np.asarray(truth["joints"], dtype=float)
    rows = []
    restored = missing = over = 0
    for index, name in enumerate(POINT_NAMES):
        row = results[name]
        if row["point_m"] is None:
            missing += 1
            rows.append({"joint": name, "restored": False, "error_mm": None})
            continue
        restored += 1
        error = float(np.linalg.norm(np.asarray(row["point_m"]) - truth_joints[JOINT_IDS[index]]) * 1000.0)
        over += error > 100.0
        rows.append({"joint": name, "restored": True, "error_mm": error,
                     "support": row["support"], "parallax_deg": row["parallax_deg"]})
    return {
        "restored": restored, "missing": missing, "error_gt_100mm": over,
        "missing_or_gt_100mm": missing + over, "rows": rows,
    }


def process_case(row, template, output_dir, run_contour_stage=True):
    case = row["pose_id"]
    case_dir = RUN / case
    runtime = load_runtime(case_dir)
    cameras, xy, confidence, valid = load_observations(case_dir / "observations/observations.json",
                                                      expected_views=3)
    contract = ObservationContract.identity(cameras, xy, confidence, valid)
    truth_path = Path(row["case_dir"]) / "scoring/truth_geometry.npz"
    truth = dict(np.load(truth_path))
    body = BodyModel(template)
    archived_g1 = load_pose(case_dir / "g1/coarse_pose.npz")
    archived_baseline = load_pose(case_dir / "baseline.npz")
    masks = load_masks(case_dir, cameras, runtime.get("quality", {}))
    cad = surface_regions(Path(runtime["inputs"]["cad"]), Path(runtime["inputs"]["surfaces"]))[:2]

    out = {"case": case, "split": row["split"], "furniture": row["furniture_id"],
           "contract": contract.receipt(), "arms": {}}

    for arm in ("A", "B"):
        started = time.perf_counter()
        results = triangulate_arm(contract, arm)
        q, t = fit_image_only(body, contract, results)
        g1_seconds = time.perf_counter() - started
        arm_row = {"triangulation": {name: {k: results[name][k] for k in
                                            ("status", "support", "parallax_deg", "rmse_px")}
                                     for name in POINT_NAMES},
                   "g1_seconds": g1_seconds,
                   "observation": observation_layer(results, truth)}
        if q is None:
            arm_row["status"] = "g1_failed"
            out["arms"][arm] = arm_row
            continue
        geom = forward(body, q, t, np.eye(4))
        arm_row["g1"] = score(geom["joints"], truth)
        arm_row["g1_pose"] = [q.tolist(), t.tolist()]
        # Byte-level reproduction of A against the sealed archive.
        if arm == "A":
            from azimuth.body import save_pose

            probe = output_dir / f"_chk_{case}_g1.npz"
            save_pose(probe, q, t)
            arm_row["g1_byte_identical"] = sha256(probe) == sha256(case_dir / "g1/coarse_pose.npz")
            probe.unlink(missing_ok=True)
        if run_contour_stage:
            started = time.perf_counter()
            qc, tc, trace = run_contour(body, cameras, masks, cad, contract, results, q, t)
            arm_row["contour_seconds"] = time.perf_counter() - started
            arm_row["contour_trace"] = trace
            geom_c = forward(body, qc, tc, np.eye(4))
            arm_row["contour"] = score(geom_c["joints"], truth)
            arm_row["contour_pose"] = [qc.tolist(), tc.tolist()]
            if arm == "A":
                from azimuth.body import save_pose

                probe = output_dir / f"_chk_{case}_contour.npz"
                save_pose(probe, qc, tc)
                arm_row["contour_byte_identical"] = sha256(probe) == sha256(case_dir / "baseline.npz")
                probe.unlink(missing_ok=True)
        out["arms"][arm] = arm_row

    # Which joints changed support between arms.
    a_tri = out["arms"]["A"]["triangulation"]
    b_tri = out["arms"].get("B", {}).get("triangulation", {})
    out["support_changes"] = [{"joint": name, "A": a_tri[name]["support"],
                               "B": b_tri[name]["support"]}
                              for name in POINT_NAMES
                              if name in b_tri and a_tri[name]["support"] != b_tri[name]["support"]]
    out["known_bad"] = KNOWN_BAD.get(case, [])
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cases", default="", help="comma separated pose ids; default all")
    parser.add_argument("--split", default="", help="train|validation")
    parser.add_argument("--template", type=Path,
                        default=Path("E:/Coding/personal/Azimuth/model/characters/smplx_neutral/SMPLX_NEUTRAL.npz"))
    parser.add_argument("--no-contour", action="store_true")
    args = parser.parse_args(argv)

    torch.set_num_threads(2)
    import cv2

    cv2.setNumThreads(2)
    args.output.mkdir(parents=True, exist_ok=True)

    roster = load_roster()
    if args.cases:
        wanted = {name.strip() for name in args.cases.split(",") if name.strip()}
        roster = [row for row in roster if row["pose_id"] in wanted]
    if args.split:
        roster = [row for row in roster if row["split"] == args.split]

    ledger = args.output / "results.jsonl"
    done = set()
    if ledger.exists():
        for line in ledger.read_text(encoding="utf-8").splitlines():
            if line.strip():
                done.add(json.loads(line)["case"])

    protocol_path = ROOT / "research/calibrated_pose/protocol.json"
    protocol_sha = sha256(protocol_path)
    (args.output / "protocol_sha256.txt").write_text(protocol_sha + "\n", encoding="utf-8")

    for row in roster:
        if row["pose_id"] in done:
            continue
        started = time.perf_counter()
        result = process_case(row, args.template, args.output, not args.no_contour)
        result["seconds"] = time.perf_counter() - started
        result["protocol_sha256"] = protocol_sha
        with ledger.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(result, default=float) + "\n")
        print(json.dumps({"case": result["case"], "split": result["split"],
                          "g1_A": result["arms"]["A"].get("g1", {}).get("joints21_mm"),
                          "g1_B": result["arms"]["B"].get("g1", {}).get("joints21_mm"),
                          "obs_A": result["arms"]["A"]["observation"]["missing_or_gt_100mm"],
                          "obs_B": result["arms"]["B"]["observation"]["missing_or_gt_100mm"],
                          "bytes_A_g1": result["arms"]["A"].get("g1_byte_identical"),
                          "bytes_A_contour": result["arms"]["A"].get("contour_byte_identical"),
                          "seconds": round(result["seconds"], 1)}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
