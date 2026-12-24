"""Host-side Blender export, readback comparison, camera and bone-edit verification."""

from __future__ import annotations

from collections import Counter
import json
import os
from pathlib import Path
import shutil
import subprocess
from time import perf_counter

import numpy as np
from PIL import Image, ImageDraw

from azimuth.core.assets import asset_entry, asset_path, course_root
from azimuth.prediction.unified._core.body import BodyModel
from azimuth.prediction.unified._core.triangulation import local_cameras
from .mesh_export import copy_furniture_obj, write_obj
from .scene_contract import (
    CAMERA_MAX_ERROR_PX, EDIT_SPECS, EDITABLE_BONES, EXPECTED_SHAPES, FACE_COUNT, JOINT_COUNT,
    JOINT_NAMES, JOINT_PARENTS, MODEL_TO_CHAIR, RESULT_ARRAYS, ROOT_ROTATION_MAX_ERROR,
    THRESHOLD_MM, VERTEX_COUNT, edited_pose_for_bone, forward_course_body, parse_obj,
    position_error, sha256_file, validate_furniture, validate_result_archive,
)

COURSE_ROOT = Path(__file__).resolve().parents[3]
WORKER = COURSE_ROOT / "scripts" / "blender_worker.py"


class BlenderExportError(ValueError):
    pass


def find_blender(explicit=None):
    if explicit is not None:
        path = Path(explicit)
        if not path.is_file():
            raise BlenderExportError(f"Explicit Blender executable not found: {path}")
        return path
    candidates = []
    if os.environ.get("AZIMUTH_BLENDER"):
        candidates.append(Path(os.environ["AZIMUTH_BLENDER"]))
    which = shutil.which("blender")
    if which:
        candidates.append(Path(which))
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise BlenderExportError(
        "Blender executable not found; pass --blender <path> or set AZIMUTH_BLENDER. "
        "Pure inference remains available without Blender.")


def blender_version(blender):
    p = subprocess.run([str(blender), "--version"], capture_output=True, text=True, timeout=60)
    if p.returncode != 0:
        raise BlenderExportError("Failed to query Blender version")
    first = p.stdout.strip().splitlines()[0] if p.stdout.strip() else ""
    return first.replace("Blender ", "").strip()


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def _write(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                          encoding="utf-8")


def validate_inputs(run_dir, views_dir=None):
    run_dir = Path(run_dir).resolve()
    run = _read(run_dir / "run.json")
    if run.get("status") != "success":
        raise BlenderExportError("Only successful inference runs can be exported to Blender")
    arrays = validate_result_archive(run_dir / "result.npz")
    decision = _read(run_dir / "decision.json")
    metrics = _read(run_dir / "metrics.json")
    case = run.get("case") or run_dir.name
    source = run.get("scene_inputs", {})
    if views_dir is None and source:
        views_dir = source["views"]
    if views_dir is None:
        views_dir = COURSE_ROOT / "examples" / "cases" / case
    views_dir = Path(views_dir)
    if not (views_dir / "cameras.json").is_file() or not (views_dir / "registration.json").is_file():
        raise BlenderExportError(f"Missing case cameras/registration for {case}: {views_dir}")
    furniture_descriptor = COURSE_ROOT / "examples" / "furniture" / "armchair_high" / "furniture.json"
    furniture_obj = COURSE_ROOT / "examples" / "furniture" / "armchair_high" / "furniture.obj"
    if source:
        from azimuth.prediction.unified._core.contact_data import read_triplet
        from azimuth.prediction.unified.evidence_contract import input_identity
        furniture_descriptor = Path(source["furniture"])
        furniture_obj = furniture_descriptor.with_name("furniture.obj")
        identity = run["input_identity"]
        triplet = read_triplet(views_dir, furniture_descriptor, camera_ids=identity["camera_ids"])
        if input_identity(triplet)["fingerprint"] != identity["fingerprint"]:
            raise BlenderExportError("Original views or CAD changed")
    descriptor, furniture_vertices, furniture_faces, furniture_info = validate_furniture(
        furniture_descriptor, furniture_obj)
    template = asset_path("smplx_neutral")
    rig = asset_path("blender.authoring_rig")
    if sha256_file(template) != asset_entry("smplx_neutral")["sha256"]:
        raise BlenderExportError("SMPL-X template identity mismatch")
    if sha256_file(rig) != asset_entry("blender.authoring_rig")["sha256"]:
        raise BlenderExportError("Authoring rig identity mismatch")
    if descriptor["id"] == "armchair_high" and sha256_file(furniture_obj) != asset_entry("furniture.armchair_high_mesh")["sha256"]:
        raise BlenderExportError("Furniture OBJ identity mismatch")
    if Path(descriptor.get("mesh", "")).name != furniture_obj.name:
        raise BlenderExportError("Furniture descriptor points to a different mesh")
    cameras_raw = _read(views_dir / "cameras.json")
    registration = _read(views_dir / "registration.json")
    if len(cameras_raw) != 3:
        raise BlenderExportError("Expected three calibrated cameras")
    local_cameras_list = local_cameras(cameras_raw, registration)
    world = np.asarray(registration["world_from_furniture"], dtype=float)
    if not np.allclose(world[:3, :3].T @ world[:3, :3], np.eye(3)) or not np.isclose(
            np.linalg.det(world[:3, :3]), 1.0):
        raise BlenderExportError("Invalid rigid furniture registration")
    # Host expected projection uses raw K/R/t + registration independently of Blender.
    sample_joints = [0, 1, 2, 4, 5, 7, 8, 10, 11, 16, 17, 18, 19, 20, 21]
    sample_points = [arrays["refined_joints"][i] for i in sample_joints]
    sample_points += [furniture_vertices[i] for i in (0, 30, 60, 90, 120)]
    expected_projections = {}
    for raw_cam, local_cam in zip(cameras_raw, local_cameras_list, strict=True):
        K = np.asarray(raw_cam["K"], dtype=float)
        R = np.asarray(raw_cam["R"], dtype=float)
        t = np.asarray(raw_cam["t"], dtype=float)
        rows = []
        for point in sample_points:
            p = np.asarray(point, dtype=float)
            p_world = world[:3, :3] @ p + world[:3, 3]
            cam = R @ p_world + t
            if cam[2] <= 1e-9:
                raise BlenderExportError("Sample point behind calibrated camera")
            pixel = (K @ cam)[:2] / cam[2]
            rows.append([p.tolist(), pixel.tolist()])
        expected_projections[raw_cam["id"]] = rows
    return {
        "run_dir": run_dir, "run": run, "decision": decision, "metrics": metrics, "arrays": arrays,
        "case": case, "views_dir": views_dir, "furniture_descriptor": descriptor,
        "furniture_obj": furniture_obj, "furniture_info": furniture_info,
        "template": template, "rig": rig, "cameras_raw": cameras_raw,
        "local_cameras": [
            {"id": cam["id"], "K": np.asarray(cam["K"], dtype=float).tolist(),
             "R": np.asarray(cam["R"], dtype=float).tolist(),
             "t": np.asarray(cam["t"], dtype=float).tolist(),
             "width": int(cam["width"]), "height": int(cam["height"]), "image": cam.get("image", "")}
            for cam in local_cameras_list
        ],
        "expected_projections": expected_projections,
        "template_sha256": sha256_file(template), "rig_sha256": sha256_file(rig),
        "furniture_sha256": sha256_file(furniture_obj),
    }


def _run_worker(blender, action, config, output_dir, name, timeout=600):
    request = output_dir / f"{name}_request.json"
    _write(request, config)
    log = output_dir / f"{name}_blender.log"
    command = [str(blender), "-b", "--factory-startup", "--disable-autoexec", "-t", "4",
               "--python-exit-code", "1", "-P", str(WORKER), "--", action,
               str(request), str(output_dir)]
    started = perf_counter()
    with log.open("w", encoding="utf-8") as stream:
        proc = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, timeout=timeout)
    return {"exit_code": proc.returncode, "seconds": perf_counter() - started, "log": log.name}


def _combine_preview(initial_path, refined_path, target):
    with Image.open(initial_path) as left, Image.open(refined_path) as right:
        left, right = left.convert("RGB"), right.convert("RGB")
        width, height = left.size
        gap = 12
        canvas = Image.new("RGB", (width * 2 + gap, height + 44), (22, 25, 30))
        canvas.paste(left, (0, 44))
        canvas.paste(right, (width + gap, 44))
        draw = ImageDraw.Draw(canvas)
        draw.text((12, 14), "Unified v1 initial pose", fill=(235, 235, 235))
        draw.text((width + gap + 12, 14), "Geometry Refiner v2 refined pose", fill=(235, 235, 235))
        canvas.save(target)
    return target


def _expected_root(translation):
    matrix = np.eye(4)
    matrix[:3, 3] = MODEL_TO_CHAIR @ np.asarray(translation, dtype=float)
    return matrix


def export_blender(run_dir, *, blender=None, timeout=600, render_extra=None):
    from ..contracts import validate_output_path
    validate_output_path(Path(run_dir) / "blender")
    blender = find_blender(blender)
    version = blender_version(blender)
    data = validate_inputs(run_dir)
    run_dir = data["run_dir"]
    output = run_dir / "blender"
    if output.exists():
        raise BlenderExportError(f"Blender output directory already exists; refusing to overwrite: {output}")
    output.mkdir(parents=True, exist_ok=False)
    planned = ("interaction.blend", "initial.obj", "refined.obj", "furniture.obj",
               "preview_initial.png", "preview_refined.png", "preview_comparison.png",
               "export_receipt.json", "verification.json")
    if any((output / name).exists() for name in planned):
        raise BlenderExportError("Blender export targets already exist")
    arrays = data["arrays"]
    write_obj(output / "initial.obj", arrays["v1_vertices"], arrays["faces"])
    write_obj(output / "refined.obj", arrays["refined_vertices"], arrays["faces"])
    copy_furniture_obj(data["furniture_obj"], output / "furniture.obj")
    if render_extra is None:
        render_extra = data["case"] == "fresh_rest"
    config = {
        "source_rig": str(data["rig"]), "template": str(data["template"]),
        "source_rig_sha256": data["rig_sha256"], "template_sha256": data["template_sha256"],
        "result_npz": str(run_dir / "result.npz"),
        "furniture_obj": str(data["furniture_obj"]), "furniture_obj_sha256": data["furniture_sha256"],
        "furniture": data["furniture_descriptor"],
        "cameras": data["local_cameras"], "expected_projections": data["expected_projections"],
        "editable_bones": list(EDITABLE_BONES), "render_extra": bool(render_extra),
        "output_dir": str(output),
    }
    export_log = _run_worker(blender, "export_scene", config, output, "export_scene", timeout)
    if export_log["exit_code"] != 0:
        raise BlenderExportError(
            f"Blender scene export failed with exit {export_log['exit_code']}; see {output / export_log['log']}")
    receipt = _read(output / "export_receipt.json")
    projection = _read(output / "camera_projection.json")
    if not projection.get("passed"):
        raise BlenderExportError("Blender camera projection verification failed")
    _combine_preview(output / "preview_initial.png", output / "preview_refined.png",
                     output / "preview_comparison.png")
    # Independent readback process.
    readback_cfg = {"blend": str(output / "interaction.blend"), "blend_sha256": receipt["blend_sha256"]}
    verify_log = _run_worker(blender, "verify_scene", readback_cfg, output, "verify_scene", timeout)
    if verify_log["exit_code"] != 0:
        raise BlenderExportError(
            f"Blender readback failed with exit {verify_log['exit_code']}; see {output / verify_log['log']}")
    readback = _read(output / "blender_readback.json")
    with np.load(output / "readback_geometry.npz", allow_pickle=False) as rb:
        geometry = {key: np.asarray(rb[key]) for key in rb.files}
    geometry_rows = []
    passed = True
    for stage, prefix in (("initial", "v1"), ("refined", "refined")):
        vertices_err = position_error(geometry[f"{stage}_vertices"], arrays[f"{prefix}_vertices"])
        joints_err = position_error(geometry[f"{stage}_joints"], arrays[f"{prefix}_joints"])
        expected_root = _expected_root(arrays[f"{prefix}_translation"])
        root = np.asarray(geometry[f"{stage}_root"], dtype=float)
        root_rot = float(np.abs(root[:3, :3] - expected_root[:3, :3]).max())
        root_trans_mm = float(np.linalg.norm(root[:3, 3] - expected_root[:3, 3]) * 1000.0)
        stats = readback["humans"][stage]
        stage_pass = bool(
            vertices_err["max_mm"] <= THRESHOLD_MM and joints_err["max_mm"] <= THRESHOLD_MM
            and root_rot <= ROOT_ROTATION_MAX_ERROR and root_trans_mm <= THRESHOLD_MM
            and stats["bone_count"] == JOINT_COUNT and stats["pose_bone_count"] == JOINT_COUNT
            and stats["vertices"] == VERTEX_COUNT and stats["triangles"] == FACE_COUNT
            and stats["vertex_groups"] == JOINT_COUNT and stats["armature_modifier"]
            and stats["parents"] == [None, *JOINT_PARENTS]
            and stats["driven_correctives"] == 9 * len(EDITABLE_BONES))
        passed = passed and stage_pass
        geometry_rows.append({
            "human": stage, "joints_count": joints_err["count"], "joints_max_mm": joints_err["max_mm"],
            "joints_mean_mm": joints_err["mean_mm"], "joints_worst": JOINT_NAMES[joints_err["worst_index"]],
            "vertices_count": vertices_err["count"], "vertices_max_mm": vertices_err["max_mm"],
            "vertices_mean_mm": vertices_err["mean_mm"], "vertices_worst_index": vertices_err["worst_index"],
            "topology_faces": stats["triangles"], "bones": stats["bone_count"],
            "vertex_groups": stats["vertex_groups"],
            "root_rotation_matrix_max_error": root_rot,
            "root_translation_mm": root_trans_mm, "passed": stage_pass,
        })
    furniture_source, furniture_faces = parse_obj(data["furniture_obj"])
    furniture_error = position_error(geometry["furniture_vertices"], furniture_source)
    floor_z = float(geometry["floor_z"][0])
    furniture_pass = bool(furniture_error["max_mm"] <= THRESHOLD_MM
                          and readback["furniture_vertices"] == 144
                          and readback["furniture_polygons"] == 108
                          and abs(floor_z - data["furniture_descriptor"]["floor_z"]) <= 1e-9)
    passed = passed and furniture_pass
    # Edit validation (fresh_rest or any successful case; run on all to be safe but only render fresh_rest).
    edit_cfg = {
        "blend": str(output / "interaction.blend"),
        "edits": [dict(spec) for spec in EDIT_SPECS],
        "render_edit_preview": data["case"] == "fresh_rest",
    }
    edit_log = _run_worker(blender, "edit_scene", edit_cfg, output, "edit_scene", timeout)
    if edit_log["exit_code"] != 0:
        raise BlenderExportError(
            f"Blender edit validation failed with exit {edit_log['exit_code']}; see {output / edit_log['log']}")
    edit_readback = _read(output / "bone_edit_validation.json")
    with np.load(output / "edit_geometry.npz", allow_pickle=False) as edit_npz:
        edit_arrays = {key: np.asarray(edit_npz[key]) for key in edit_npz.files}
    body = BodyModel(data["template"])
    weights = None
    with np.load(data["template"], allow_pickle=False) as template_npz:
        weights = np.asarray(template_npz["weights"], dtype=float)
    edit_results = {}
    for spec in EDIT_SPECS:
        name = spec["name"]
        human = spec["human"]
        prefix = "v1" if human == "initial" else "refined"
        base_pose = arrays[f"{prefix}_pose"]
        translation = arrays[f"{prefix}_translation"]
        rest_basis = receipt["rest_bases"][human][spec["bone"]]
        expected_before = forward_course_body(body, base_pose, translation)
        edited_native = edited_pose_for_bone(base_pose, rest_basis, spec["joint_index"],
                                             axis=spec["axis"], degrees=spec["angle_deg"])
        expected_edited = forward_course_body(body, edited_native, translation)
        phase_metrics = {}
        for phase, expected in (("before", expected_before), ("edited", expected_edited),
                                ("restored", expected_before)):
            vertices_err = position_error(edit_arrays[f"{name}_{phase}_vertices"], expected["vertices"])
            joints_err = position_error(edit_arrays[f"{name}_{phase}_joints"], expected["joints"])
            phase_metrics[phase] = {
                "vertices_max_mm": vertices_err["max_mm"], "vertices_mean_mm": vertices_err["mean_mm"],
                "joints_max_mm": joints_err["max_mm"], "joints_mean_mm": joints_err["mean_mm"],
                "joints_worst": JOINT_NAMES[joints_err["worst_index"]],
            }
        shifted = np.linalg.norm(edit_arrays[f"{name}_edited_vertices"] - edit_arrays[f"{name}_before_vertices"], axis=1) * 1000.0
        joint_shift = np.linalg.norm(edit_arrays[f"{name}_edited_joints"] - edit_arrays[f"{name}_before_joints"], axis=1) * 1000.0
        target_index = spec["joint_index"]
        target_mask = weights[:, target_index] > 0.1
        target_motion = float(shifted[target_mask].max()) if target_mask.any() else 0.0
        pelvis_mask = weights[:, 0] > 0.5
        pelvis_motion = float(shifted[pelvis_mask].max()) if pelvis_mask.any() else 0.0
        opposite_joint = 5 if spec["bone"] == "knee.L" else (21 if target_index < 40 else 20)
        opposite_mask = weights[:, opposite_joint] > 0.1
        opposite_motion = float(shifted[opposite_mask].max()) if opposite_mask.any() else 0.0
        other_motion = float(edit_readback["edits"][name]["other_human_max_change_mm"])
        furniture_motion = float(edit_readback["edits"][name]["furniture_max_change_mm"])
        restore_diff = float(np.max(np.linalg.norm(
            edit_arrays[f"{name}_restored_vertices"] - edit_arrays[f"{name}_before_vertices"], axis=1)) * 1000.0)
        driven = edit_readback["edits"][name]["corrective_values"]
        driven_changed = bool(driven) and any(abs(value) > 1e-7 for value in driven.values())
        phase_ok = all(metrics["vertices_max_mm"] <= THRESHOLD_MM and metrics["joints_max_mm"] <= THRESHOLD_MM
                       for metrics in phase_metrics.values())
        stable_motion = opposite_motion if spec["bone"] == "knee.L" else pelvis_motion
        edit_pass = bool(phase_ok and target_motion > 1.0 and stable_motion <= THRESHOLD_MM
                         and other_motion <= THRESHOLD_MM and furniture_motion <= THRESHOLD_MM
                         and restore_diff <= THRESHOLD_MM and driven_changed)
        if spec["bone"] in ("elbow.L", "elbow.R"):
            wrist = 20 if spec["bone"] == "elbow.L" else 21
            edit_pass = edit_pass and float(joint_shift[wrist]) > 1.0
        passed = passed and edit_pass
        edit_results[name] = {
            "human": human, "bone": spec["bone"], "joint_index": target_index,
            "axis": spec["axis"], "angle_deg": spec["angle_deg"],
            "phases": phase_metrics, "target_region_skin_max_motion_mm": target_motion,
            "skin_max_motion_mm": float(shifted.max()), "pelvis_motion_mm": pelvis_motion,
            "non_associated_region_motion_mm": opposite_motion,
            "non_associated_region_joint": JOINT_NAMES[opposite_joint],
            "stability_basis": ("opposite knee skin region (SMPL-X pose corrective can shift pelvis slightly)" if spec["bone"] == "knee.L" else "pelvis skin region >0.5"),
            "wrist_joint_motion_mm": float(joint_shift[20 if spec["bone"] == "elbow.L" else (
                21 if spec["bone"] == "elbow.R" else (20 if target_index < 40 else 21))]),
            "other_human_max_change_mm": other_motion, "furniture_max_change_mm": furniture_motion,
            "restore_max_vertex_difference_mm": restore_diff,
            "corrective_key_count": len(driven), "corrective_nonzero": driven_changed,
            "corrective_values_after_edit": driven, "passed": edit_pass,
        }
    verification = {
        "status": "PASS" if passed else "FAIL",
        "stage_status": {
            "inference": "not_rerun (consumed existing sealed run result)",
            "static_mesh_export": "PASS",
            "bound_human_export": "PASS" if passed else "FAIL",
            "blender_independent_readback": "PASS" if passed else "FAIL",
            "camera_projection": "PASS" if projection.get("passed") else "FAIL",
            "bone_edit_validation": "PASS" if all(row["passed"] for row in edit_results.values()) else "FAIL",
        },
        "blender_version": version, "blender": str(blender),
        "thresholds": {"vertices_joints_max_mm": THRESHOLD_MM,
                       "root_rotation_matrix_max_error": ROOT_ROTATION_MAX_ERROR,
                       "camera_max_px": CAMERA_MAX_ERROR_PX},
        "geometry_equivalence": geometry_rows,
        "furniture": {"source_obj": str(data["furniture_obj"]),
                      "vertices": 144, "quad_faces": 108, "components": 18,
                      "max_error_mm": furniture_error["max_mm"], "floor_z_m": floor_z,
                      "bounds_min_m": receipt["furniture"]["bounds_min"],
                      "bounds_max_m": receipt["furniture"]["bounds_max"], "passed": furniture_pass},
        "camera_projection": projection,
        "readback": {"collections": readback["collections"],
                     "initial_collection_hidden": readback["initial_collection_hidden"],
                     "refined_collection_visible": readback["refined_collection_visible"],
                     "default_human": readback["default_human"],
                     "humans": {k: {kk: vv for kk, vv in v.items() if kk not in ("root_matrix",)}
                                for k, v in readback["humans"].items()}},
        "bone_edit_validation": edit_results,
        "static_exchange": {"result_npz": "source numerical arrays", "initial_obj": "initial.obj",
                            "refined_obj": "refined.obj", "furniture_obj": "furniture.obj",
                            "blend": "interaction.blend"},
        "previews": ["preview_initial.png", "preview_refined.png", "preview_comparison.png",
                     *receipt.get("previews", [])],
        "logs": {"export_scene": export_log, "verify_scene": verify_log, "edit_scene": edit_log},
        "run_identity": {"input_fingerprint": data["run"].get("input_identity", {}).get("fingerprint"),
                         "result_npz_sha256": sha256_file(run_dir / "result.npz")},
    }
    _write(output / "verification.json", verification)
    if not passed:
        raise BlenderExportError(f"Blender geometry/edit verification failed; see {output / 'verification.json'}")
    return verification


def export_run_or_demo(run_dir, *, blender=None, timeout=600):
    from ..contracts import project_root
    run_dir = Path(run_dir).resolve()
    if project_root() not in run_dir.parents:
        raise BlenderExportError("Export outside project")
    if (run_dir / "result.npz").is_file():
        verification = export_blender(run_dir, blender=blender, timeout=timeout)
        return {run_dir.name: verification}
    results = {}
    for case_dir in sorted(p for p in run_dir.iterdir() if p.is_dir() and (p / "result.npz").is_file()):
        results[case_dir.name] = export_blender(case_dir, blender=blender, timeout=timeout)
    if not results:
        raise BlenderExportError("No course results to export")
    return results
