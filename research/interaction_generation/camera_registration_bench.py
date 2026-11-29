"""Paired synthetic silhouette registration and frozen coarse-to-refiner replay."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from .camera_registration import project, register_camera
from .camera_registration_observations import render_observation
from .p0_benchmark import (AUDIT, EXP2, Inputs, _array_hashes, _case, _certificate_matches,
                           _compact, _file_sha, _init_worker, _runtime, _write_json)


FUSION_SHA = "6ac2a078c835e514871ccb2f14e0ed043e2df07e"
FRONTENDS = ("exp2_metrics.py", "exp2_baseline.py", "exp3_fusion.py")
PREFIX = "p1-camera-cad-reg-"


def _frontend(root):
    import interaction_generation

    interaction_generation.__path__.append(str(root))
    from .exp2_baseline import joints
    from .exp2_metrics import evaluate_pose
    from .exp3_fusion import fit_pose
    return joints, evaluate_pose, fit_pose


def load_matrix(exp2, model, inputs):
    verified = inputs.read(exp2 / "verification.json")
    corpus = inputs.read(exp2 / "corpus.json", verified["inputs"]["corpus.json"])
    inputs.bind(model, corpus["model_sha256"])
    records = {r["id"]: r for r in corpus["cases"]}
    dataset = inputs.read(exp2 / "dataset/manifest.json", verified["inputs"]["dataset/manifest.json"])
    fits = inputs.read(exp2 / "coarse/summary.json", verified["inputs"]["coarse/summary.json"])
    official_cache = {}
    for entry in fits["shard_summaries"]:
        path = inputs.bind(entry["path"], entry["sha256"])
        # Each detector receipt was generated from the same manifest/RGB and DWPose assets.
        rows = inputs.read(path)["rows"]
        for row in rows:
            if not row.get("slice", "").startswith("tier"):
                continue
            case_id, tier = row["case_id"], row["tier"]
            official_cache[case_id, tier] = row["rgb_sha256"]
    jobs = {}
    for item in dataset["render_manifests"]:
        path = inputs.bind(item["path"], item["sha256"]).parent / "_render_work"
        for job in inputs.read(path / "jobs.json")["frames"]:
            if job["tier"] in (0, 1, 2):
                ident = job["case_id"], job["tier"], job["view"]
                if ident in jobs:
                    raise ValueError(f"Duplicate archived render job {ident}.")
                jobs[ident] = job, inputs.bind(path / f"{job['case_id']}.npz")

    cases = {}
    for ident, row in records.items():
        case = _case(inputs, row, row["contacts"])
        ref = inputs.bind(row["reference_pose"], row["reference_sha256"])
        cases[ident] = case | {"id": ident, "betas": row["betas"], "reference": str(ref)}
    matrix = []
    for row in dataset["rows"]:
        case_id, tier = row["case_id"], row["tier"]
        if tier not in (0, 1, 2):
            continue
        camera_ids = [c["id"] for c in row["cameras_input"]]
        if camera_ids != row["view_ids"] or camera_ids != ["main", "left", "right"]:
            raise ValueError("Unexpected EXP2 camera order.")
        source_views = []
        for view, image, digest in zip(camera_ids, row["rgb_files"], row["rgb_sha256"], strict=True):
            job, asset = jobs[case_id, tier, view]
            truth = row["cameras_truth"][len(source_views)]
            if job["camera"] != truth or Path(job["path"]).resolve() != Path(image).resolve():
                raise ValueError("Render job and frozen RGB camera disagree.")
            source_views.append(dict(job=job, meshes=asset, rgb=inputs.bind(image, digest)))
        if official_cache[case_id, tier] != row["rgb_sha256"]:
            raise ValueError("Detector cache RGB identity changed.")
        cache = inputs.bind(exp2 / f"coarse/{case_id}/tier{tier}/observations.json")
        if row["target_betas"] != cases[case_id]["betas"]:
            raise ValueError("Archived target shape disagrees with the verifier model.")
        matrix.append((cases[case_id], row, source_views, cache))
    if set((c["case_id"], row["tier"]) for c, row, _, _ in matrix) != {
        (case_id, tier) for case_id in cases for tier in range(3)
    } or len(matrix) != 36:
        raise ValueError("Expected 12 cases in each of three tiers.")
    return matrix


def _camera_metrics(vertices, truth, current):
    target, _ = project(vertices, truth)
    predicted, _ = project(vertices, current)
    distance = np.linalg.norm(predicted - target, axis=1)
    a, b = (np.asarray(cam["R"]) for cam in (truth, current))
    ta, tb = (np.asarray(cam["t"]) for cam in (truth, current))
    degrees = np.rad2deg(Rotation.from_matrix(b @ a.T).magnitude())
    return dict(vertex_reprojection_p50_px=float(np.median(distance)),
                vertex_reprojection_p90_px=float(np.quantile(distance, .9)),
                rotation_error_deg=float(degrees), centre_error_mm=float(1000 * np.linalg.norm(a.T @ ta - b.T @ tb)),
                focal_error_pct=float(100 * (current["K"][0][0] / truth["K"][0][0] - 1)))


def _registration(case, row, views, directory):
    from .node_b import read_triangular_obj

    vertices, faces = read_triangular_obj(Path(case["cad_obj"]))
    new_cameras, reports = [], []
    for initial, source in zip(row["cameras_input"], views, strict=True):
        tick = perf_counter()
        job = source["job"]
        with np.load(source["meshes"], allow_pickle=False) as scene:
            if not np.array_equal(vertices, scene["cad_vertices"]) or not np.array_equal(faces, scene["cad_faces"]):
                raise ValueError("CAD differs between registration and archived render assets.")
            masks = render_observation(vertices, faces, scene[job["mesh"] + "_vertices"], scene["faces"],
                                       job["camera"], job["occluder"])
        obs_path = directory / (initial["id"] + "-masks.npz")
        np.savez_compressed(obs_path, **masks)
        started = perf_counter()
        estimate = register_camera(vertices, faces, initial, masks["visible"], occluded=masks["occluded"])
        elapsed = perf_counter() - started
        after = estimate.camera
        new_cameras.append(after)
        # Scores below use the renderer's camera, after the estimate has been fixed.
        truth = job["camera"]
        reports.append(asdict(estimate) | {
            "initial": initial, "view": initial["id"], "rgb": str(source["rgb"]),
            "observation": obs_path.name, "observation_sha256": _file_sha(obs_path),
            "visible_fraction": float(masks["visible"].sum() / masks["amodal"].sum()),
            "score_before": _camera_metrics(vertices, truth, initial),
            "score_after": _camera_metrics(vertices, truth, after),
            "registration_s": elapsed, "observation_and_registration_s": perf_counter() - tick,
        })
    _write_json(directory / "registration.json", reports)
    return new_cameras


def _coarse(request):
    from .body import load_shape_pose, save_shape_pose

    case, row, views, cache, model, directory, frontend = request
    cv2.setNumThreads(1)
    corrected = _registration(case, row, views, directory)
    joints, score, fit = _frontend(frontend)
    original = row["cameras_input"]
    raw = {k: None if v is None else tuple(np.asarray(v[n]) for n in ("xy", "scores", "box"))
           for k, v in Inputs().read(cache).items()}
    if list(raw) != row["view_ids"]:
        raise ValueError("Frozen DWPose view order disagrees with cameras.")
    body, _, _ = _runtime(model, case)
    records, poses = [], {}
    for mode in (("equal", "anchored") if row["tier"] == 2 else ("equal",)):
        fits = {}
        for condition, cameras in (("initial", original), ("registered", corrected)):
            key = mode, condition
            tick = perf_counter()
            if condition == "registered" and cameras == original:
                pose, detail = fits["initial"]
            else:
                pose, detail = fit(body, cameras, raw, anchored=mode == "anchored")
            fits[condition] = pose, detail
            record = dict(case_id=case["case_id"], family=case["family"], tier=row["tier"], mode=mode,
                          condition=condition, available=pose is not None, coarse_s=perf_counter() - tick,
                          n_triangulated=detail["n_triangulated"], pose=None)
            tag = "-".join(key)
            _write_json(directory / (tag + "-routing.json"), detail)
            if pose is not None:
                q, t = pose
                path = directory / (tag + "-coarse.npz")
                save_shape_pose(path, q, t, np.asarray(case["betas"], np.float32))
                record.update(pose=path.name, pose_sha256=_file_sha(path), arrays=_array_hashes(q, t))
                poses[key] = pose
            records.append(record)
    # Reference body coordinates are read only after both camera and pose inference.
    rq, rt, _ = load_shape_pose(case["reference"])
    rj = joints(body, rq, rt)
    for record in records:
        if record["available"]:
            q, t = poses[record["mode"], record["condition"]]
            record.update(score(joints(body, q, t), rj, q, rq))
    _write_json(directory / "coarse.json", records)
    return records


def _delivery(request):
    from .body import load_shape_pose, save_shape_pose
    from .robust_refiner import refine

    case, model, coarse, directory = request
    if not coarse["available"]:
        return dict(accepted=False, reason="no_coarse_pose")
    pose = directory / coarse["pose"]
    if _file_sha(pose) != coarse["pose_sha256"]:
        raise ValueError("Coarse pose changed between fit and delivery.")
    q, t, betas = load_shape_pose(pose)
    body, verifier, cad = _runtime(model, case)
    contacts = case["contacts"]
    raw = verifier.evaluate(q, t, cad, contacts)
    tick = perf_counter()
    solved = refine(body, verifier, cad, q, t, contacts)
    elapsed = perf_counter() - tick
    final = verifier.evaluate(solved["q"], solved["t"], cad, contacts)
    _certificate_matches(final, solved["report"], coarse["pose"])
    tag = f"{coarse['mode']}-{coarse['condition']}"
    output = directory / (tag + "-refined.npz")
    save_shape_pose(output, solved["q"], solved["t"], betas)
    _write_json(directory / (tag + "-certificate.json"),
                dict(raw=raw, final=final, trace=solved["trace"]))
    angle = np.rad2deg((Rotation.from_rotvec(q[1:]).inv() *
                        Rotation.from_rotvec(solved["q"][1:])).magnitude())
    base = solved["foundation"]
    fallback = ((base is not None and base["route"] == "contact_seeded_fallback") or
                solved["upper_init"] == "analytic_fallback")
    passed = final["status"] == "pass"
    return dict(accepted=passed, direct=bool(passed and not fallback and max(angle) <= 25.),
                fallback=bool(fallback), local_max_deg=float(max(angle)), solve_s=elapsed,
                pose=output.name, pose_sha256=_file_sha(output),
                source=coarse["pose"], raw=_compact(raw), final=_compact(final))


def run(args):
    output = args.output
    if (not output.is_relative_to(AUDIT) or output == AUDIT
            or not output.relative_to(AUDIT).parts[0].startswith(PREFIX)):
        raise ValueError("P1 writes only to a new P1 local audit directory.")
    output.mkdir(exist_ok=False, parents=True)
    data = Inputs()
    matrix = load_matrix(args.exp2, args.smplx, data)
    if args.case:
        matrix = [row for row in matrix if row[0]["case_id"] in args.case]
        if {row[0]["case_id"] for row in matrix} != set(args.case):
            raise ValueError("Unknown development-only case ID.")
    frontend = output / "frozen_frontends"
    frontend.mkdir()
    for name in FRONTENDS:
        blob = subprocess.check_output(["git", "show", FUSION_SHA + ":research/interaction_generation/" + name],
                                       cwd=AUDIT.parents[1])
        (frontend / name).write_bytes(blob)
        data.bind(frontend / name)
    source_roots = (AUDIT.parents[1] / "research/interaction_generation",)
    for directory in source_roots:
        for path in directory.glob("*.py"):
            data.bind(path)
    _write_json(output / "protocol.json", dict(
        locked=True, training=0, external_api=0, fusion_sha=FUSION_SHA, p05_base="51cf139",
        starting_git_sha=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        planned_case_ids=sorted({case["case_id"] for case, _, _, _ in matrix}),
        registration_input="visible CAD pixels and foreground exclusion exported from frozen EXP2 render jobs",
        scoring="furniture vertex reprojection against held camera, EXP2 22 joints and limb angles",
        delivery="P0.5 independent original verifier, identical C reference contact graph per pair",
        stop_after_registration=args.registration_only, workers=args.workers,
        command=[sys.executable, "-B", "-m", __spec__.name, *sys.argv[1:]],
        inputs={str(path): digest for path, digest in data.hashes.items()},
    ))
    by_case = {}
    for case, row, views, cache in matrix:
        target = output / "cases" / case["case_id"] / f"tier{row['tier']}"
        target.mkdir(parents=True, exist_ok=False)
        by_case[case["case_id"], row["tier"]] = case, row, views, cache, target

    started = perf_counter()
    if args.registration_only:
        cv2.setNumThreads(1)
        for case, row, views, _, target in by_case.values():
            _registration(case, row, views, target)
            print("REGISTER", case["case_id"], row["tier"], flush=True)
        data.verify_unchanged()
        return
    coarse_rows, deliveries = [], {}
    unique = {}
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker) as pool:
        coarse_jobs = [pool.submit(_coarse, (case, row, views, cache, args.smplx, target, frontend))
                       for case, row, views, cache, target in by_case.values()]
        for completed in as_completed(coarse_jobs):
            records = completed.result()
            print("COARSE", records[0]["case_id"], records[0]["tier"],
                  [round(r["mpjpe_mm"], 1) if r["available"] else None for r in records], flush=True)
            coarse_rows.extend(records)
        _write_json(output / "coarse.json", coarse_rows)
        for record in coarse_rows:
            case_id, tier = record["case_id"], record["tier"]
            case, _, _, _, target = by_case[case_id, tier]
            key = (case_id, record.get("arrays", {}).get("q_t"))
            if key not in unique:
                unique[key] = pool.submit(_delivery, (case, args.smplx, record, target))
            deliveries.setdefault(unique[key], []).append(record)
        finished = []
        for completed in as_completed(deliveries):
            delivery = completed.result()
            for record in deliveries[completed]:
                case_id, tier = record["case_id"], record["tier"]
                case, _, _, _, target = by_case[case_id, tier]
                upstream = deliveries[completed][0]
                result_dir = (by_case[upstream["case_id"], upstream["tier"]][-1]
                              .relative_to(output).as_posix())
                finished.append(dict(coarse=record, delivery=delivery, delivery_dir=result_dir))
                print("DELIVERY", case_id, tier, record["mode"], record["condition"], delivery["accepted"],
                      flush=True)
    data.verify_unchanged()
    summary = dict(seconds=perf_counter() - started, inputs_unchanged=True, case_tiers=len(matrix),
                   total_cells=len(finished), unique_delivery_fits=len(unique),
                   routes=Counter(row["delivery"].get("reason", "evaluated") for row in finished),
                   rows=sorted(finished, key=lambda r: tuple(r["coarse"][k] for k in
                               ("tier", "case_id", "mode", "condition"))),
                   protocol_sha256=_file_sha(output / "protocol.json"))
    _write_json(output / "summary.json", summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exp2", type=lambda p: Path(p).resolve(strict=True), default=EXP2)
    parser.add_argument("--smplx", type=lambda p: Path(p).resolve(strict=True), required=True)
    parser.add_argument("--output", type=lambda p: Path(p).resolve(), required=True)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--case", action="append", help="Development subset, never used for the formal matrix")
    parser.add_argument("--registration-only", action="store_true", help="Debug only the camera stage")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
