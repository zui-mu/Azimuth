"""Run the E3 paired G0/G1 experiment and independently score held-out geometry."""

import argparse
import os
from pathlib import Path
import sys
from time import perf_counter

import cv2
import numpy as np
from PIL import Image, ImageDraw
import torch

from azimuth.body import BodyModel, load_pose
from ..asset_contract import sha256
from ..assets.roundtrip import forward, read_json, read_table_obj, write_json
from ..camera.media import checked_run, render_worker, require_inputs
from ..camera.track import camera_from_record
from ..observations.keypoints import (
    JOINT_IDS, POINT_NAMES, detect_observations, ideal_observations, load_detector, save_observations,
)
from . import coarse


def patharg(value):
    return Path(value).resolve()


def read_track(path, manifest, cad, template):
    track = read_json(path)
    audit = read_json(path.parent / "e2_verification.json")
    if (track["schema_version"] != "e2-camera-track/1" or audit["status"] != "pass"
            or track["asset_manifest_sha256"] != sha256(manifest)
            or track["cad_sha256"] != sha256(cad)
            or track["template_sha256"] != sha256(template)):
        raise ValueError("E3 requires the passing E2 camera track for these exact assets")
    ids = track["stop_frame_ids"]
    rows = {row["id"]: row for row in track["frames"]}
    if len(set(ids)) != 5 or len(rows) != audit["frame_count"]:
        raise ValueError("Missing or repeated E2 frame IDs")
    chosen = [rows[i] for i in ids]
    if any(sha256(path.parent / row["relative_rgb"]) != row["source_sha256"] for row in chosen):
        raise ValueError("E2 empty-source RGB hash mismatch")
    return chosen


def source_mesh(args, output):
    source = read_json(args.truth_lock)["assets"]
    if source["cad"]["file_sha256"] != sha256(args.cad) or source["model"]["model_sha256"] != sha256(args.template):
        raise ValueError("F2 truth uses a different CAD or body template")
    body = BodyModel(args.template)
    q, t = load_pose(args.truth_pose)
    result = forward(body, q, t, np.eye(4))
    file = output / "truth_geometry.npz"
    np.savez_compressed(file, **result, faces=body.faces)
    return file, result


def pose_process(args, observation, output, logs, tag, *, cwd=None):
    base = [sys.executable, "-B", "-m", "video_guided_pose", "geometry-fit", "--template", args.template,
            "--output", output]
    env = None
    if cwd is not None:
        env = os.environ.copy()
        env["PYTHONPATH"] = os.pathsep.join(str(Path(p).resolve())
                                           for p in env.get("PYTHONPATH", "").split(os.pathsep) if p)
    checked_run([*base, "--observations", observation], logs, tag, timeout=180, cwd=cwd, env=env)
    receipt = read_json(output / "fit.json")
    if receipt["status"] == "fit":
        checked_run([*base, "--verify"], logs, tag + "_reload", timeout=60, cwd=cwd, env=env)
    return receipt


def errors_mm(points, ground):
    errors = np.linalg.norm(points-ground, axis=-1)*1000.
    return {"count": len(errors), "mean_mm": float(errors.mean()), "median_mm": float(np.median(errors)),
            "max_mm": float(errors.max())}


def point_scores(points, truth):
    differences = {name: float(np.linalg.norm(points[name]["point_m"]-truth[j])*1000.)
                   for name, j in zip(POINT_NAMES, JOINT_IDS, strict=True) if points[name]["point_m"] is not None}
    errors = list(differences.values())
    return {"used_count": len(errors), "denominator": len(JOINT_IDS), "by_point_mm": differences,
            "median_mm": float(np.median(errors)) if errors else None, "max_mm": max(errors) if errors else None}


def lean_degrees(joints):
    hip = (joints[1] + joints[2])/2.
    shoulder = (joints[16] + joints[17])/2.
    lateral = joints[2] - joints[1]
    front = np.cross([0., 0., 1.], lateral)
    front /= np.linalg.norm(front)
    spine = shoulder - hip
    return float(np.rad2deg(np.arctan2(front @ spine, spine[2])))


def score_arm(path, truth, holdout):
    receipt = read_json(path / "fit.json")
    tri = point_scores(read_json(path / "triangulation.json"), truth["joints"])
    result = {"status": receipt["status"], "triangulated": tri}
    if receipt["status"] != "fit":
        return result
    reload = read_json(path / "pose_readback.json")
    with np.load(path / "coarse_geometry.npz", allow_pickle=False) as mesh:
        joints, target = mesh["joints"], truth["joints"]
        joint_ids = np.array(JOINT_IDS)
        shifted = joints - joints[0]
        truth_shifted = target - target[0]
        hold = camera_from_record(holdout)
        target_uv, _, visibility = ideal_observations([holdout], target)
        target_px, valid = target_uv[0], visibility[0]
        projected = [hold.project(p) for p in joints[joint_ids]]
        hold_residual = np.linalg.norm(np.array([point for point, depth in projected])-target_px, axis=1)
        supported = valid & np.array([depth > .04 for _, depth in projected])
        pelvis = (joints[0]-target[0])*1000.
        result.update(readback=reload["status"], pelvis_xyz_mm=pelvis.tolist(),
                      pelvis_error_mm=float(np.linalg.norm(pelvis)),
                      absolute_mpjpe=errors_mm(joints[joint_ids], target[joint_ids]),
                      root_aligned_mpjpe=errors_mm(shifted[joint_ids], truth_shifted[joint_ids]),
                      all55_absolute=errors_mm(joints, target),
                      skin_absolute=errors_mm(mesh["vertices"], truth["vertices"]),
                      wrists_ankles_mm={name: float(np.linalg.norm(joints[j]-target[j])*1000.)
                                       for name, j in zip(POINT_NAMES, JOINT_IDS, strict=True)
                                       if "wrist" in name or "ankle" in name},
                      lean_deg=lean_degrees(joints), truth_lean_deg=lean_degrees(target),
                      heldout_mean_px=float(hold_residual[supported].mean()) if supported.any() else None,
                      heldout_point_count=int(supported.sum()), heldout_frame_id=holdout["id"])
    return result


def write_board(output, rows, truth_folder, result_folders):
    tile = (320, 180)
    stages = [("TRUTH RGB", truth_folder), *[(name, path) for name, path in result_folders.items()]]
    board = Image.new("RGB", (tile[0]*len(rows), (tile[1]+26)*len(stages)), "#171e24")
    draw = ImageDraw.Draw(board)
    for r, (name, folder) in enumerate(stages):
        for c, row in enumerate(rows):
            x, y = c*tile[0], r*(tile[1]+26)
            label = f"{name}   {row['id']}" + ("   HELD OUT" if c == 4 else "")
            draw.text((x+6, y+5), label, fill="white")
            if folder:
                with Image.open(folder / f"{row['id']}.png") as img:
                    board.paste(img.resize(tile, Image.Resampling.LANCZOS), (x, y+26))
            else:
                draw.text((x+12, y+75), "No pose from input evidence", fill="white")
    board.save(output / "e3_comparison.png")


def fingerprint(path):
    with np.load(path / "coarse_geometry.npz", allow_pickle=False) as mesh:
        return [mesh[k].tobytes() for k in ("q_native", "t_native_m")]


def run_compare(args, argv):
    torch.set_num_threads(2)
    cv2.setNumThreads(2)
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    require_inputs(args.manifest, args.cad, args.template)
    rows = read_track(args.track, args.manifest, args.cad, args.template)
    fit_rows, holdout = rows[:4], rows[4]
    begin = perf_counter()
    write_json(out / "protocol.json", {"command": [sys.executable, "-B", "-m", "video_guided_pose",
                                                  "geometry-compare", *argv], "truth_pose_sha256": sha256(args.truth_pose),
               "truth_lock_sha256": sha256(args.truth_lock), "e2_track_sha256": sha256(args.track),
               "template_sha256": sha256(args.template), "fit_frame_ids": [row["id"] for row in fit_rows],
               "holdout_frame_id": holdout["id"], "minimum_parallax_deg": coarse.MIN_PARALLAX_DEG,
               "robust_pixel_window": coarse.INNER_PX, "iterations": [30, 80], "g0_median_gate_mm": 1.})
    cad, faces = read_table_obj(args.cad)
    cad_file = out / "cad.npz"
    np.savez_compressed(cad_file, vertices=cad, faces=faces)
    refs = out / "scoring"
    refs.mkdir()
    body_mesh, truth = source_mesh(args, refs)
    truth_images = refs / "rgb"
    truth_images.mkdir()
    render_worker(args.blender, "render_pose", {"cad_mesh": str(cad_file), "body_mesh": str(body_mesh),
                  "frames": rows}, truth_images)
    write_json(refs / "holdout.json", {"frame": holdout,
               "rgb_sha256": sha256(truth_images / f"{holdout['id']}.png")})
    ideal = ideal_observations(fit_rows, truth["joints"])
    g0 = save_observations(out / "g0_input", fit_rows, ideal, "ideal")
    receipts = {"G0": pose_process(args, g0, out / "G0", out, "g0")}
    # The detector is neither loaded nor run until the exact projection leg is sealed.
    detector, weights = load_detector(args.weights)
    observed, raw = detect_observations(fit_rows, truth_images, detector)
    g1 = save_observations(out / "g1_input", fit_rows, observed, "DWPose", raw=raw, weights=weights)
    receipts["G1"] = pose_process(args, g1, out / "G1", out, "g1")
    cameras = [camera_from_record(row) for row in fit_rows]
    matched = coarse.triangulate(cameras, ideal[0], observed[1], ideal[2] & observed[2])
    write_json(out / "g0_g1_mask_triangulation.json", matched)
    isolation = out / "isolated_replay"
    isolation.mkdir()
    clean_observation = isolation / "observations.json"
    clean_observation.write_bytes(g1.read_bytes())
    clean_observation.with_suffix(".npz").write_bytes(g1.with_suffix(".npz").read_bytes())
    substitute = isolation / f"{holdout['id']}.png"
    Image.new("RGB", (holdout["width"], holdout["height"]), "#444444").save(substitute)
    isolated = pose_process(args, clean_observation, isolation / "fit", isolation, "g1", cwd=isolation)
    invariant = isolated["status"] == receipts["G1"]["status"]
    if isolated["status"] == receipts["G1"]["status"] == "fit":
        invariant &= fingerprint(isolation/"fit") == fingerprint(out/"G1")
    scores = {name: score_arm(out / name, truth, holdout) for name in ("G0", "G1")}
    scores["G0_G1mask"] = point_scores(matched, truth["joints"])
    tri = scores["G0"]["triangulated"]
    l2 = (tri["used_count"] == len(JOINT_IDS) and tri["median_mm"] < 1.
          and scores["G0"].get("readback") == "pass" and invariant)
    diagrams = {}
    for name, receipt in receipts.items():
        diagrams[name] = None
        if receipt["status"] == "fit":
            path = out / name / "rgb"
            path.mkdir()
            render_worker(args.blender, "render_pose", {"cad_mesh": str(cad_file),
                          "body_mesh": str(out / name / "coarse_geometry.npz"), "frames": rows}, path)
            diagrams[name] = path
    write_board(out, rows, truth_images, diagrams)
    complete = l2 and all(r["status"] == "fit" for r in receipts.values())
    write_json(out / "e3_verification.json", {"status": "pass" if complete else "fail",
               "l2_numeric": l2, "g1_without_scoring_assets_identical": invariant,
               "replacement_holdout_sha256": sha256(substitute),
               "scores": scores, "wall_seconds": perf_counter()-begin})
    lines = ["# E3 同姿 G0/G1 几何粗摆", "", f"L2 数值回环 {'通过' if l2 else '待验'}。"
             f" G1 隔离复跑姿态一致 {invariant}。", "",
             "| 条件 | 三角点 | 三角误差中位 (mm) | 骨盆误差 (mm) | 绝对 MPJPE (mm) | 去根 MPJPE (mm) | 留出平均 (px) |",
             "| --- | --- | --- | --- | --- | --- | --- |"]
    for name in ("G0", "G1", "G0_G1mask"):
        row = scores[name]
        points = row if name == "G0_G1mask" else row["triangulated"]
        values = (points["median_mm"], row.get("pelvis_error_mm"), row.get("absolute_mpjpe", {}).get("mean_mm"),
                  row.get("root_aligned_mpjpe", {}).get("mean_mm"), row.get("heldout_mean_px"))
        pretty = ["—" if v is None else f"{v:.4f}" for v in values]
        lines.append(f"| {name} | {points['used_count']}/{points['denominator']} | {' | '.join(pretty)} |")
    lines += ["", "已知姿态来自同 CAD 与模板的历史 P6C 中性姿态。"
              " 几何初姿和物理合格分别验收，本轮记录首次几何结果。"]
    (out / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"E3 L2={l2} G0={scores['G0']['status']} G1={scores['G1']['status']}")
    return 0 if complete else 1


def main(command, argv):
    if command == "geometry-fit":
        return coarse.main(argv)
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("track", "manifest", "cad", "template", "truth-pose", "truth-lock", "weights", "blender", "output"):
        parser.add_argument("--" + name, type=patharg, required=True)
    return run_compare(parser.parse_args(argv), argv)
