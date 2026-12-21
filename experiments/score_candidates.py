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
from azimuth.pipeline.candidate_replay import ROOT, source_identity
from experiments.historical_inputs import history, RESULTS
from experiments.candidate_batch import arguments, observe, read_doc, summarize, tasks

SIDES = ("left", "right")


def bind_reference(root, task, reference):
    old = reference.get("historical")
    if (identity(task) != reference["prediction_id"] or
            (old is not None and (old["id"] != task["case_id"] or old["style"] != task["style"]))):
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
    equivalent = compare(ledger, reference.get("historical"))
    return dict(status="success", execution_status="success", scoring_completeness="complete",
                physical_verdict=diagnostics["final"]["combined"], legacy=ledger, exact=equivalent,
                historical_equivalence=verdict(equivalent), diagnostics=diagnostics, verification=certificates)


STAGE_FIELDS = {"joint_error_mm", "reference_projection_px", "height_mae_mm", "lift_matches",
                "chair_hit", "floor_hit", "collision_free", "seat_supported", "seat_gap_mm", "foot_heights_mm"}
FIELDS = {*STAGES, "method", "joint_drift_mm", "image_landmark_change_px", "image_observations"}


def compare(ledger, historical):
    for record in (ledger, historical):
        if (not isinstance(record, dict) or not FIELDS <= record.keys()
                or any(not isinstance(record[s], dict) or set(record[s]) != STAGE_FIELDS for s in STAGES)):
            return None
    return canonical({k: ledger[k] for k in FIELDS}) == canonical({k: historical[k] for k in FIELDS})


def verdict(exact):
    return "not_comparable" if exact is None else ("exact" if exact else "mismatch")


def acceptance(ids, rows, mode):
    if mode not in ("historical", "score"):
        raise ValueError("Invalid evaluation mode")
    summary = summarize(ids, rows)
    done = [r for r in rows.values() if r["status"] == "success"]
    complete = len(done) == len(ids) and all(r["scoring_completeness"] == "complete" for r in done)
    exact = sum(r["exact"] is True for r in done)
    mismatch = sum(r["exact"] is False for r in done)
    compared = exact + mismatch
    passed = complete and exact == len(ids)
    historical = mode == "historical"
    summary.update(executed=len(rows), compared=compared, exact=exact, mismatch=mismatch,
                   not_comparable=len(ids)-compared, execution_status="success" if complete else "failed",
                   scoring_completeness="complete" if complete else "incomplete",
                   equivalence_status=("PASS" if passed else "FAIL") if historical else "NOT_REQUIRED")
    return summary, complete and (passed or not historical)


def main():
    args = arguments("score")
    trace = observe(args, scoring=True)
    start = perf_counter()
    work = tasks(args)
    seal = read_doc(args, "seal.json", args.seal_hash)
    refs = read_doc(args, "references.json", args.references_hash)
    ids = [task["task_id"] for task in work]
    if seal["inputs"] != args.plan_hash or not refs.keys() <= set(ids) or not seal["predictions"].keys() <= set(ids):
        raise ValueError("Wrong prediction or reference ledger")
    folder = args.destination
    folder.mkdir()
    historical = args.mode == "historical"
    binding = dict(evaluation_id=args.evaluation_id, prediction_run=args.run_id, inputs=args.plan_hash,
                   seal=args.seal_hash, references=args.references_hash, version="candidate-score/2",
                   mode=args.mode, policies=["expanded/1", "body/1"], threads=trace["threads"],
                   source=source_identity(), scripts={p.name: sha256_file(p)
                                                    for p in (ROOT / "experiments").glob("*.py")})
    if historical:
        trusted, coverage = history(args.project, work)
        binding.update(results=RESULTS, coverage=write_once(folder / "input_lock_coverage.json", coverage))
    write_once(folder / "evaluation.json", binding)
    rows = {}
    for task in work:
        key = task["task_id"]
        if key not in seal["predictions"]:
            continue
        try:
            data, receipt = reload_prediction(args.project, args.directory / "predictions", task,
                                              seal["predictions"][key])
            ref = refs[key]
            if historical and canonical(ref) != canonical(trusted[key]):
                raise ValueError("Untrusted historical reference or result")
            row = evaluate(args.project, task, ref, data, receipt["evidence"])
            write_once(folder / (key + ".json"), row.pop("verification"))
        except (ValueError, KeyError, TypeError, IndexError, OSError, RuntimeError, BadZipFile) as exc:
            row = dict(status="failed", execution_status="failed", scoring_completeness="incomplete",
                       physical_verdict="NOT_CHECKED", historical_equivalence="not_comparable", error=str(exc))
        rows[key] = row
        print(key, row.get("error", row.get("exact")), flush=True)
    summary, accepted = acceptance(ids, rows, args.mode)
    write_once(folder / "metrics.json", dict(rows=rows, **summary))
    trace["seconds"] = perf_counter() - start
    write_once(folder / "scoring_access_trace.json", trace)
    print(summary)
    if trace["denied"] or not accepted:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
