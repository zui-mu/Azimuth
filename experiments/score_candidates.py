"""Independent historical metrics and R4-E certificates from sealed native poses."""
import json
from time import perf_counter
from zipfile import BadZipFile

import numpy as np
from scipy.spatial.transform import Rotation
import torch

from azimuth.adapters.assets import resolve_project_target, resolve_project_context
from azimuth.camera.io import camera_vector, load_case_camera_bundle
from azimuth.camera.projection import project_joints
from azimuth.human.body import BodyModel
from azimuth.human.serialization import load_pose_archive
from azimuth.pipeline.prediction import STAGES, identity, reload_prediction, write_once, canonical
from azimuth.pipeline.run_lock import collect_input_identity, sha256_file
from azimuth.pipeline.verify_pose import request_for
from azimuth.verification.environment import verify
from azimuth.verification.policies import aggregate
from azimuth.verification.rules import EXPANDED_DEPTH_MM, SEAT_WINDOW_MM, foot_heights
from experiments.candidate_batch import arguments, observe, read_doc, summarize, tasks

SIDES = ("left", "right")


def bind_reference(root, task, reference):
    old = reference["historical"]
    if (identity(task) != reference["prediction_id"] or old["id"] != task["case_id"]
            or old["style"] != task["style"]):
        raise ValueError("Wrong evaluation binding")
    ctx = resolve_project_context(root)
    views = resolve_project_target(ctx, task["input_identity"]["case_directory"], label="views")
    bundle = load_case_camera_bundle(views)
    inputs = collect_input_identity(views, bundle)
    inputs["case_directory"] = views.relative_to(ctx.project_root).as_posix()
    if inputs != task["input_identity"]:
        raise ValueError("Changed evaluation views")
    folder = resolve_project_target(ctx, reference["path"], label="evaluation reference")
    if (folder.parent.name != task["case_id"] or folder.name != "reference"
            or folder.parents[3] != views.parents[4]):
        raise ValueError("Mismatched study or pose")
    files = {}
    for name in ("quality.json", "pose.npz", "mesh.npz"):
        path = resolve_project_target(ctx, folder / name, label="evaluation member")
        if sha256_file(path) != reference["files"][name]:
            raise ValueError("Reference hash mismatch")
        files[name] = path
    quality = json.loads(files["quality.json"].read_bytes())
    if quality["id"] != task["case_id"] or quality["height_mm"] != reference["height_mm"]:
        raise ValueError("Changed reference metadata")
    with np.load(files["mesh.npz"], allow_pickle=False) as mesh:
        expected = torch.tensor(mesh["joints_m"])
    if expected.shape != (55, 3) or not torch.isfinite(expected).all():
        raise ValueError("Invalid reference joints")
    return bundle.to_records(), expected, load_pose_archive(files["pose.npz"]), quality


def errors(fitted, expected, q, target):
    offset = fitted - expected
    rotation = Rotation.from_rotvec(q[0]) * Rotation.from_rotvec(target[0]).inv()
    return dict(pelvis_mm=offset[0].norm().item()*1000,
                root_deg=float(np.rad2deg(rotation.magnitude())),
                rel21_mm=((fitted[1:22]-fitted[0])-(expected[1:22]-expected[0])).norm(dim=-1).mean().item()*1000,
                abs22_mm=offset[:22].norm(dim=-1).mean().item()*1000,
                abs55_mm=offset.norm(dim=-1).mean().item()*1000)


def legacy(fitted, expected, heights, records, compat):
    cameras = torch.stack([camera_vector(r) for r in records])[None]
    size = torch.tensor([[r["width"], r["height"]] for r in records])[:, None, :]
    projected, depth = project_joints(expected[None, :22], cameras)
    pixels, _ = project_joints(fitted[None, :22], cameras)
    valid = (depth > 0) & ((projected >= 0) & (projected <= 1)).all(-1)
    if not valid.any():
        raise ValueError("No projected reference joints")
    residual = ((pixels[0]-projected[0])*size).norm(dim=-1)[valid[0]].mean().item()
    check = compat["final"]
    feet = foot_heights(check)
    return dict(joint_error_mm=(fitted[:22]-expected[:22]).norm(dim=-1).mean().item()*1000,
                reference_projection_px=residual, height_mae_mm=(feet-heights).abs().mean().item(),
                lift_matches=int(((feet > 8) == (heights > 8)).sum()),
                chair_hit=bool(any(check["intersecting_triangles_by_component"].values())
                               or check["components_enclosed_by_human_mesh"]
                               or check["maximum_sampled_penetration_mm"] > EXPANDED_DEPTH_MM),
                floor_hit=check["ground_penetration_mm"] > EXPANDED_DEPTH_MM,
                collision_free=compat["collision_free"], seat_supported=compat["seat_supported"],
                seat_gap_mm=compat["seat_gap_mm"], foot_heights_mm=feet.tolist())


def evaluate(root, task, reference, stages, evidence):
    records, expected, target, quality = bind_reference(root, task, reference)
    heights = torch.tensor([quality["height_mm"][k] for k in SIDES])
    ledger, diagnostics, certificates, joints = {}, {}, {}, {}
    pins = task["assets"]
    for name in STAGES:
        state = stages[name]
        request = request_for(root, state, task["configuration"]["furniture"],
                              policy="expanded/1", body_policy="body/1")
        if (request.template.digest != pins["smplx_neutral_template"]["sha256"]
                or request.version != task["configuration"]["furniture_version"]
                or any(request.members[k][1] != pins[v]["sha256"] for k, v in (
                    ("cad_mesh", "chair_cad_mesh"), ("collision_contract", "chair_cad"),
                    ("collision_regions", request.furniture_id + ".collision_regions")))):
            raise ValueError("Wrong verification body or chair")
        cert = verify(request)
        certificates[name] = cert
        body = BodyModel(request.template.path, expected_sha256=request.template.digest)
        q, t = map(torch.from_numpy, state.to_arrays())
        fitted = body(q, t, mesh=False)[1]
        joints[name] = fitted
        compat = cert["compatibility"]
        ledger[name] = legacy(fitted, expected, heights, records, compat)
        gaps = compat["final"]["seat_gap_mm"]
        near = [v for v in gaps.values() if v is not None and SEAT_WINDOW_MM[0] <= v <= SEAT_WINDOW_MM[1]]
        diagnostics[name] = dict(**errors(fitted, expected, state.pose, target.pose),
                                 reference_feet_mm=heights.tolist(), reference_seat_mm=quality["geometry"]["seat_gap_mm"],
                                 seat_mm=gaps, near_sides=len(near), support_sets="NOT_CHECKED",
                                 combined=aggregate([cert["policy_status"], cert["checks"]["contact"]["status"],
                                                     cert["checks"]["statics"]["status"]]))
    drift = (joints["final"][:22] - joints["initial"][:22]).norm(dim=-1).mean().item()*1000
    if drift != evidence["joint_drift_mm"]:
        raise ValueError("Inconsistent runtime joint drift")
    ledger.update(method=evidence["method"], joint_drift_mm=drift,
                  image_landmark_change_px=evidence["image_error_px_after"]-evidence["image_error_px_before"],
                  image_observations=evidence["image_observations"])
    historical = reference["historical"]
    compared = {k: historical[k] for k in ledger}
    return dict(status="success", legacy=ledger, exact=canonical(ledger) == canonical(compared),
                diagnostics=diagnostics, verification=certificates)


def main():
    args = arguments("score")
    trace = observe(args, scoring=True)
    start = perf_counter()
    work = tasks(args)
    seal = read_doc(args, "seal.json", args.seal_hash)
    refs = read_doc(args, "references.json", args.references_hash)
    ids = [task["task_id"] for task in work]
    if seal["inputs"] != args.plan_hash or set(ids) != set(refs) or not seal["predictions"].keys() <= set(ids):
        raise ValueError("Wrong prediction or reference ledger")
    folder = args.directory / args.name
    folder.mkdir()
    rows = {}
    for task in work:
        key = task["task_id"]
        if key not in seal["predictions"]:
            continue
        try:
            data, receipt = reload_prediction(args.project, args.directory / "predictions", task,
                                              seal["predictions"][key])
            row = evaluate(args.project, task, refs[key], data, receipt["evidence"])
            write_once(folder / (key + ".json"), row.pop("verification"))
        except (ValueError, KeyError, OSError, RuntimeError, BadZipFile) as exc:
            row = dict(status="failed", error=str(exc))
        rows[key] = row
        print(key, row.get("error", row.get("exact")), flush=True)
    summary = summarize(ids, rows)
    write_once(folder / "metrics.json", dict(rows=rows, **summary))
    trace["seconds"] = perf_counter() - start
    write_once(folder / "scoring_access_trace.json", trace)
    print(summary)
    if trace["denied"] or summary["success"] != summary["total"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
