"""Build calibrated RGB, DWPose and G1 evidence and independent supervision."""

from pathlib import Path
import json
import shutil
from time import perf_counter

import cv2
import numpy as np
import torch

from azimuth.body import BodyModel, load_pose
from azimuth.silhouette import _camera_vertices, _zbuffer
from ..asset_contract import sha256
from ..assets.posed import export_bound_pose
from ..assets.roundtrip import forward, read_json, read_table_obj, write_json
from ..camera.media import render_worker, require_inputs
from ..camera.track import camera_from_record, verify_cad_witness
from ..geometry.coarse import fit_arm, verify_pose
from ..geometry.distal import landmarks
from ..geometry.pilot import read_track
from ..observations.keypoints import (CONFIDENCE_MIN, INDICES, JOINT_IDS, POINT_NAMES, detect_observations,
                                      load_detector, save_observations)
from .contracts import FIT_IDS, HOLDOUT_IDS, check_hash, load_observation, load_supervision, validate_lineage


def calibrated_rows(assets, cad_vertices):
    track_path = assets["track"]
    baseline = read_track(track_path, assets["manifest"], assets["cad"], assets["template"])
    track = read_json(track_path)
    if tuple(row["id"] for row in baseline[:4]) != FIT_IDS:
        raise ValueError("L4 must use the first four frozen E3 fit views")
    rows = {row["id"]: row for row in track["frames"]}
    selected = [rows[key] for key in FIT_IDS + HOLDOUT_IDS]
    for row in selected:
        check_hash(track_path.parent / row["relative_rgb"], row["source_sha256"])
        verify_cad_witness(row, cad_vertices)
    return selected


def private_visibility(rows, joints, vertices, body_faces, cad_vertices, cad_faces):
    """Project named joints and test associated skin against the CAD/body depth."""
    points = joints[JOINT_IDS]
    combined = np.concatenate((vertices, cad_vertices))
    faces = np.concatenate((body_faces, cad_faces + len(vertices)))
    positions, valid = [], []
    for row in rows:
        camera = camera_from_record(row)
        width, height = camera.width, camera.height
        uv, depth = _camera_vertices(camera, combined, width, height)
        zbuf, owners = _zbuffer(uv, depth, faces, width, height, need_owners=True)
        p, z = _camera_vertices(camera, points, width, height)
        mask = np.zeros(len(p), dtype=bool)
        for i, (x, y) in enumerate(np.floor(p).astype(int)):
            if z[i] <= .04 or not (0 <= x < width and 0 <= y < height):
                continue
            if owners[y, x] < len(body_faces) and zbuf[y, x] > 0.:
                # The joint lies beneath its own skin. A foreground surface
                # substantially closer than this local shell masks supervision.
                shell_tolerance_m = .09 if JOINT_IDS[i] in (1, 2, 16, 17) else .055
                mask[i] = abs(z[i] - 1. / zbuf[y, x]) <= shell_tolerance_m
        positions.append(p)
        valid.append(mask)
    return np.asarray(positions, dtype=np.float32), np.asarray(valid)


def point_map():
    table = [dict(index=i, mapping="unmapped") for i in range(133)]
    for name, (index, kind, target, _) in landmarks().items():
        if index is not None:
            table[index].update(name=name, mapping=kind, smplx_index=target)
    for index, name, joint in zip(INDICES, POINT_NAMES, JOINT_IDS, strict=True):
        table[index].update(name=name, mapping="body_joint_target", smplx_index=joint,
                            detector_kind="estimated_joint")
    return table


def prepare(inventory_path, protocol, assets, output):
    inventory = read_json(inventory_path)
    plan = read_json(protocol)
    if inventory["schema"] != "azimuth-l4-inventory/1" or inventory["train_count"] < 4:
        raise ValueError("L4 requires four independently certified training lineages before rendering")
    registered = inventory["accepted"]
    validate_lineage(registered)
    if inventory["train_count"] != 4 or inventory["regression_count"] != 1:
        raise ValueError("This L4 slice requires exactly four train roots and one fixed regression root")
    if ([row["pose_id"] for row in registered if row["split"] == "train_seen"] != plan["poses"]
            or [row["pose_id"] for row in registered if row["split"] == "regression_seen"] != plan["seen_regression"]):
        raise ValueError("Accepted sources must match the ordered pose identities locked in the L4 protocol")
    output.mkdir(parents=True, exist_ok=False)
    for dir_name in ("runtime", "supervision", "rgb", "authored_blender"):
        (output / dir_name).mkdir()
    started = perf_counter()
    torch.set_num_threads(2)
    cv2.setNumThreads(2)
    require_inputs(assets["manifest"], assets["cad"], assets["template"])
    detector, weights = load_detector(assets["detector"])
    body = BodyModel(assets["template"])
    cv, cf = read_table_obj(assets["cad"])
    rows = calibrated_rows(assets, cv)
    cad_mesh = output / "cad.npz"
    np.savez_compressed(cad_mesh, vertices=cv, faces=cf)
    write_json(output / "point_map.json", point_map())
    cases = []
    for row in registered:
        ident = row["pose_id"]
        cert, pose_path = Path(row["certificate"]), Path(row["pose"])
        check_hash(cert, row["certificate_sha256"])
        check_hash(pose_path, row["pose_sha256"])
        check_hash(assets["cad"], row["cad_sha256"])
        check_hash(assets["template"], row["template_sha256"])
        q, t = load_pose(pose_path)
        mesh = forward(body, q, t, np.eye(4))
        score_folder, rgb = output / "supervision" / ident, output / "rgb" / ident
        score_folder.mkdir()
        rgb.mkdir()
        private_mesh = score_folder / "truth_geometry.npz"
        np.savez_compressed(private_mesh, **mesh, faces=body.faces)
        render_worker(assets["blender"], "render_pose", dict(cad_mesh=str(cad_mesh), body_mesh=str(private_mesh),
                                                           frames=rows), rgb)
        if row["source_family"].startswith("l4-authored-"):
            authored = output / "authored_blender" / ident
            authored.mkdir()
            export_bound_pose(assets["manifest"], assets["cad"], assets["template"], assets["blender"],
                              pose_path, None, authored, identity=f"L4_authored_{ident}",
                              comparison="independent authored CAD recipe", reopen=False)
        image_hashes = [sha256(rgb / f"{camera['id']}.png") for camera in rows]
        uv, visible = private_visibility(rows, mesh["joints"], mesh["vertices"], body.faces, cv, cf)
        arrays = score_folder / "supervision.npz"
        np.savez_compressed(arrays, q=q, t=t, **mesh, uv_px=uv, visible=visible)
        proof = read_json(cert)
        write_json(score_folder / "supervision.json", dict(
            pose_id=ident, split=row["split"], pose_sha256=row["pose_sha256"], arrays_sha256=sha256(arrays),
            frames=rows, image_sha256=image_hashes, visibility_basis="joint depth versus nearest posed skin or CAD",
            declared_graph=proof["declared_graph"], contact_proof=proof["certificate"]["contacts"],
            explicit_clearance_m=proof["clearance_m"]))
        observed, detections = detect_observations(rows, rgb, detector)
        write_json(score_folder / "all_detections.json", dict(frames=detections, weights_sha256=weights))
        runtime = output / "runtime" / ident
        runtime.mkdir()
        fit = runtime / "g1"
        fit.mkdir()
        e3 = save_observations(runtime / "g1_input", rows[:4], tuple(a[:4] for a in observed),
                               "DWPose", raw=detections[:4], weights=weights)
        result = fit_arm(e3, assets["template"], fit)
        case = dict(pose_id=ident, split=row["split"], source_family=row["source_family"], fit_status=result["status"],
                    triangulated=result["triangulated"], sources_rendered=6,
                    detected_frames=sum(item["body_detected"] for item in detections),
                    gt_visible_joint_counts=visible.sum(axis=1).tolist(), mesh_sha256=sha256(private_mesh))
        if result["status"] == "fit":
            if verify_pose(assets["template"], fit):
                raise ValueError(f"{ident}: independent G1 pose reload failed")
            pixels = np.zeros((4, 133, 2))
            confidence = np.zeros((4, 133))
            valid = np.zeros((4, 133), dtype=bool)
            for index, item in enumerate(detections[:4]):
                if item["body_detected"]:
                    pixels[index] = item["uv133_px"]
                    confidence[index] = np.clip(item["scores133"], 0., 1.)
                    valid[index] = ((confidence[index] >= CONFIDENCE_MIN) & (pixels[index] >= 0.).all(axis=1)
                                    & (pixels[index] < [rows[index]["width"], rows[index]["height"]]).all(axis=1))
            np.savez_compressed(runtime / "observations.npz", uv_px=pixels, confidence=confidence, valid=valid)
            tri = runtime / "triangulation.json"
            shutil.copyfile(fit / "triangulation.json", tri)
            doc = dict(schema="azimuth-l4-runtime/1", pose_id=ident, cameras=rows[:4],
                       arrays_sha256=sha256(runtime / "observations.npz"), triangulation_sha256=sha256(tri),
                       initial_sha256=result["coarse_pose_sha256"], cad_sha256=row["cad_sha256"],
                       template_sha256=row["template_sha256"], detector_sha256=weights,
                       source_rgb_sha256=image_hashes[:4], camera_track_sha256=sha256(assets["track"]))
            write_json(runtime / "observations.json", doc)
            case["runtime_manifest_sha256"] = sha256(runtime / "observations.json")
        cases.append(case)
        print(ident, result["status"], result["triangulated"], flush=True)
    with (output / "lineage.jsonl").open("w", encoding="utf-8") as stream:
        for row, case in zip(registered, cases, strict=True):
            stream.write(json.dumps(dict(row, **{k: case[k] for k in ("mesh_sha256", "detected_frames")}),
                                    ensure_ascii=False) + "\n")
    split = dict(version="l4-development/1", seed=plan["seed"], cases=cases,
                 same_pose_holdout_frames=HOLDOUT_IDS, arrangement="fixed_four_seen_and_one_seen_regression")
    write_json(output / "split.json", split)
    write_json(output / "manifest.json", dict(schema="azimuth-l4-dataset/1", split_sha256=sha256(output / "split.json"),
                                             lineage_sha256=sha256(output / "lineage.jsonl"), protocol_sha256=sha256(protocol),
                                             asset_sha256={key: sha256(assets[key]) for key in ("cad", "template", "track", "manifest")},
                                             inventory_sha256=sha256(inventory_path), wall_seconds=perf_counter()-started))


def verify_dataset(dataset, assets):
    manifest = read_json(dataset / "manifest.json")
    check_hash(dataset / "split.json", manifest["split_sha256"])
    check_hash(dataset / "lineage.jsonl", manifest["lineage_sha256"])
    for key, digest in manifest["asset_sha256"].items():
        if key in assets:
            check_hash(assets[key], digest)
    cases = read_json(dataset / "split.json")["cases"]
    for case in cases:
        pose_id = case["pose_id"]
        label, _ = load_supervision(dataset / "supervision" / pose_id / "supervision.json", pose_id, case["split"])
        for frame, digest in zip(label["frames"], label["image_sha256"], strict=True):
            check_hash(dataset / "rgb" / pose_id / f"{frame['id']}.png", digest)
        if case["fit_status"] == "fit":
            runtime = dataset / "runtime" / pose_id
            check_hash(runtime / "observations.json", case["runtime_manifest_sha256"])
            load_observation(runtime / "observations.json", runtime / "g1/coarse_pose.npz",
                             assets["cad"], assets["template"])
    fit_count = sum(c["split"] == "train_seen" and c["fit_status"] == "fit" for c in cases)
    print(f"Verified {len(cases)} pose rows, {fit_count}/4 training G1 fits")
    return fit_count == 4
