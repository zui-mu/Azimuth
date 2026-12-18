"""Headless Blender human pose export/readback adapter (no bpy import in runtime)."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
from time import perf_counter

import numpy as np
import torch

from azimuth.core.coordinates import MODEL_TO_CHAIR
from azimuth.core.rotations import axis_angle_to_matrix, rotation_matrix_to_axis_angle
from azimuth.core.transforms import RigidTransform
from azimuth.human.body import BodyModel
from azimuth.human.pose import validate_pose, validate_translation
from azimuth.human.serialization import load_pose_archive
from azimuth.human.skeleton import JOINT_NAMES, JOINT_COUNT, SKELETON_PARENT_NAMES

DEFAULT_WORKER = Path(__file__).resolve().parents[3] / "scripts" / "blender_human_worker.py"
THRESHOLD_MM = 1.0
ROOT_ROTATION_MAX_ERROR = 2e-6
EDIT_DEGREES = 20.0
REQUIRED_ASSET_KEYS = ("source_body", "source_pose", "template", "cad", "reference_pose", "body")
INPUT_ASSET_KEYS = ("source_body", "source_pose", "template", "cad", "reference_pose")
SUPPORTED_SCHEMA_VERSIONS = ("1.0", "1.1")
_SHA_RE = re.compile(r"[0-9a-f]{64}\Z")


class BlenderHumanError(ValueError):
    """Raised when the bound-human Blender worker or identity contract fails."""


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _is_link_like(path):
    path = Path(path)
    return path.is_symlink() or bool(getattr(path, "is_junction", lambda: False)())


def _check_no_link_path(path, *, ancestors=False):
    current = Path(os.path.abspath(path))
    if ancestors:
        while True:
            if (current.exists() or current.is_symlink()) and _is_link_like(current):
                raise BlenderHumanError(f"Link/junction path is forbidden: {current}")
            if current.parent == current:
                return
            current = current.parent
    elif (current.exists() or current.is_symlink()) and _is_link_like(current):
        raise BlenderHumanError(f"Link/junction path is forbidden: {current}")


def _norm_path(path):
    raw = Path(os.path.abspath(path))
    resolved = raw.resolve(strict=False)
    return os.path.normcase(str(raw)), os.path.normcase(str(resolved))


def _same_path(left, right):
    return _norm_path(left) == _norm_path(right)


def _validate_sha(value, label):
    if not isinstance(value, str) or not _SHA_RE.fullmatch(value):
        raise BlenderHumanError(f"Invalid lowercase SHA-256 for {label}")
    return value


def _binding_structure_valid(binding):
    if not isinstance(binding, dict):
        return False
    try:
        _validate_sha(binding.get("sha256"), "binding.sha256")
    except BlenderHumanError:
        return False
    if binding.get("parents") != [None, *SKELETON_PARENT_NAMES]:
        return False
    if binding.get("vertices") != 10475 or isinstance(binding.get("vertices"), bool):
        return False
    if binding.get("triangles") != 20908 or isinstance(binding.get("triangles"), bool):
        return False
    return True


def validate_binding(binding):
    if not _binding_structure_valid(binding):
        raise BlenderHumanError("Invalid or incomplete bound-human binding")
    return binding


def binding_matches(actual, expected):
    if not _binding_structure_valid(actual) or not _binding_structure_valid(expected):
        return False
    return all(actual.get(key) == expected.get(key) for key in ("sha256", "parents", "vertices", "triangles"))


def validate_bound_manifest(manifest):
    version = manifest.get("schema_version") if isinstance(manifest, dict) else None
    if not isinstance(version, str) or version not in SUPPORTED_SCHEMA_VERSIONS:
        raise BlenderHumanError("unsupported schema_version")
    if manifest.get("asset_type") != "bound_blend" or manifest.get("uniform_scale") != 1.0:
        raise BlenderHumanError("Unsupported bound human manifest schema")
    if manifest.get("joint_order") != list(JOINT_NAMES):
        raise BlenderHumanError("Joint order differs from the registered 55-joint order")
    binding = manifest.get("binding")
    if not _binding_structure_valid(binding):
        raise BlenderHumanError("Invalid or incomplete manifest binding")
    if version == "1.1":
        if not isinstance(manifest.get("asset_lineage"), dict) or not manifest["asset_lineage"]:
            raise BlenderHumanError("Schema 1.1 requires non-empty asset_lineage")
        if "reference_pose_values_equal" in manifest and not isinstance(manifest["reference_pose_values_equal"], bool):
            raise BlenderHumanError("reference_pose_values_equal must be boolean")
    return manifest


def _asset_entry_valid(entry, key):
    if not isinstance(entry, dict):
        raise BlenderHumanError(f"Invalid asset entry for {key}")
    if not isinstance(entry.get("asset_key"), str) or not entry["asset_key"]:
        raise BlenderHumanError(f"Missing asset_key for {key}")
    if not isinstance(entry.get("format"), str) or not entry["format"]:
        raise BlenderHumanError(f"Missing format for {key}")
    filename = entry.get("filename")
    if not isinstance(filename, str) or not filename or Path(filename).is_absolute() or "\\" in filename:
        raise BlenderHumanError(f"Invalid relative filename for {key}")
    if ".." in Path(filename).parts:
        raise BlenderHumanError(f"Parent traversal forbidden in filename for {key}")
    _validate_sha(entry.get("sha256"), f"{key}.sha256")


def verify_manifest_assets(manifest_path, *, replacements=None, stage="complete"):
    if stage not in {"complete", "inputs"}:
        raise BlenderHumanError("stage must be 'complete' or 'inputs'")
    manifest_path = Path(manifest_path)
    _check_no_link_path(manifest_path)
    if not manifest_path.is_file():
        raise BlenderHumanError(f"Missing manifest: {manifest_path}")
    manifest = validate_bound_manifest(_read_json(manifest_path))
    assets = manifest.get("assets")
    if not isinstance(assets, dict) or not assets:
        raise BlenderHumanError("manifest assets must be a non-empty object")
    required = INPUT_ASSET_KEYS if stage == "inputs" else REQUIRED_ASSET_KEYS
    missing = [key for key in required if key not in assets]
    if missing:
        raise BlenderHumanError(f"manifest missing required assets: {missing}")
    replacements = replacements or {}
    if not isinstance(replacements, dict):
        raise BlenderHumanError("replacements must be a mapping")
    unknown = sorted(set(replacements) - set(assets))
    if unknown:
        raise BlenderHumanError(f"replacements reference unknown assets: {unknown}")
    folder = manifest_path.resolve().parent
    for key, entry in assets.items():
        _asset_entry_valid(entry, key)
        if stage == "inputs" and key == "body":
            continue
        path = Path(replacements[key]) if key in replacements else folder / entry["filename"]
        _check_no_link_path(path)
        path = path.resolve()
        if not path.is_file():
            raise BlenderHumanError(f"missing file for {key}: {path}")
        actual = sha256_file(path)
        if actual != entry["sha256"]:
            raise BlenderHumanError(f"SHA-256 mismatch for {key}: {actual} != {entry['sha256']}")
    return manifest


def _safe_output_dir(output_dir, planned_names, forbidden_paths=()):
    output_dir = Path(output_dir)
    _check_no_link_path(output_dir, ancestors=True)
    if output_dir.exists() and not output_dir.is_dir():
        raise BlenderHumanError("Output path is not a directory")
    targets = [output_dir / name for name in planned_names]
    for target in targets:
        if target.exists() or target.is_symlink():
            raise BlenderHumanError(f"Refusing to overwrite existing output: {target}")
        for forbidden in forbidden_paths:
            if _same_path(target, forbidden):
                raise BlenderHumanError("Output path aliases an input or protected human body")
    return output_dir, targets


def _run_worker(blender, worker, action, config, output_dir, *, timeout=180):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    request = output_dir / f"{action}_request.json"
    _write_json(request, config)
    command = [str(blender), "-b", "--factory-startup", "--disable-autoexec", "-t", "4",
               "--python-exit-code", "1", "-P", str(worker), "--", action, str(request), str(output_dir)]
    start = perf_counter()
    log_path = output_dir / f"{action}_blender.log"
    with open(log_path, "w", encoding="utf-8") as log:
        result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=False, timeout=timeout)
    receipt = {"command": command, "exit_code": result.returncode, "seconds": perf_counter() - start, "log": str(log_path)}
    _write_json(output_dir / f"{action}_receipt.json", receipt)
    if result.returncode != 0:
        raise BlenderHumanError(f"Blender {action} failed with exit code {result.returncode}; see {log_path}")
    return receipt


def edited_pose_for_bone(pose, rest_basis, joint_index, *, axis=(1, 0, 0), degrees=EDIT_DEGREES):
    if isinstance(joint_index, (bool, np.bool_)) or not isinstance(joint_index, (int, np.integer)):
        raise BlenderHumanError("joint_index must be an integer")
    joint_index = int(joint_index)
    if joint_index < 1 or joint_index >= JOINT_COUNT:
        raise BlenderHumanError("joint_index must be a non-root SMPL-X joint")
    rest = np.asarray(rest_basis, dtype=float)
    if rest.shape != (3, 3) or not np.isfinite(rest).all():
        raise BlenderHumanError("rest_basis must be a finite 3x3 matrix")
    axis = np.asarray(axis, dtype=float)
    if axis.shape != (3,) or not np.isfinite(axis).all() or not np.linalg.norm(axis) > 0:
        raise BlenderHumanError("edit axis must be a finite non-zero 3-vector")
    if isinstance(degrees, bool) or not np.isfinite(float(degrees)):
        raise BlenderHumanError("edit angle must be finite")
    axis_native = MODEL_TO_CHAIR.T @ (rest @ axis)
    delta = axis_angle_to_matrix(torch.as_tensor(axis_native * np.deg2rad(float(degrees)), dtype=torch.float32))
    base = np.asarray(pose, dtype=np.float32)
    matrix = (axis_angle_to_matrix(torch.from_numpy(base[joint_index])) @ delta).double().numpy()
    result = base.copy()
    result[joint_index] = np.asarray(rotation_matrix_to_axis_angle(matrix), dtype=np.float32)
    return result


def edited_pose(pose, elbow_rest, degrees=EDIT_DEGREES):
    return edited_pose_for_bone(pose, elbow_rest, 18, axis=(1, 0, 0), degrees=degrees)


def forward_expected(body, pose, translation, placement=None):
    placement = np.eye(4) if placement is None else np.asarray(placement, dtype=float)
    transform = RigidTransform.from_homogeneous(placement)
    with torch.inference_mode():
        vertices, joints = body(torch.from_numpy(np.asarray(pose, dtype=np.float32)),
                                torch.from_numpy(np.asarray(translation, dtype=np.float32)))
    return {"vertices": transform.transform_points(vertices.numpy()),
            "joints": transform.transform_points(joints.numpy())}


def expected_geometry(manifest, pose_path, template_path, *, body=None, pose=None, translation=None, template_sha=None):
    manifest = validate_bound_manifest(manifest)
    if pose is None or translation is None:
        archive = load_pose_archive(pose_path)
        pose, translation = archive.pose, archive.translation
    if body is None:
        body = BodyModel(template_path, expected_sha256=template_sha)
    placement = np.asarray(manifest["furniture_from_source_world"], dtype=float)
    corrected = edited_pose(pose, manifest["left_elbow_rest_basis"])
    initial = forward_expected(body, pose, translation, placement)
    edited = forward_expected(body, corrected, translation, placement)
    return {"before": initial, "edited": edited, "restored": initial,
            "root": np.asarray(manifest["furniture_from_armature"], dtype=float)}


def _position_error(actual, expected):
    actual = np.asarray(actual, dtype=float)
    expected = np.asarray(expected, dtype=float)
    if actual.shape != expected.shape or not np.isfinite(actual).all() or not np.isfinite(expected).all():
        raise BlenderHumanError("Incompatible or non-finite geometry arrays")
    errors = np.linalg.norm(actual - expected, axis=1) * 1000.0
    return {"count": int(len(errors)), "max_mm": float(errors.max()),
            "p95_mm": float(np.percentile(errors, 95)), "worst_index": int(errors.argmax())}


def export_posed_body(blender, source_body, template, pose, translation, output_dir, *,
                      expected_binding, expected_sha256=None, expected_source_body_sha256=None,
                      editable_bones=None, worker=None, timeout=180):
    pose = validate_pose(pose)
    translation = validate_translation(translation)
    if not _binding_structure_valid(expected_binding):
        raise BlenderHumanError("expected_binding must be complete and valid")
    if expected_sha256 is None:
        raise BlenderHumanError("expected template SHA-256 is required")
    _validate_sha(expected_sha256, "expected_sha256")
    source_body = Path(source_body)
    template = Path(template)
    _check_no_link_path(source_body)
    _check_no_link_path(template)
    if not source_body.is_file():
        raise BlenderHumanError(f"Missing source bound human: {source_body}")
    if not template.is_file():
        raise BlenderHumanError(f"Missing template: {template}")
    actual_template_sha = sha256_file(template)
    if actual_template_sha != expected_sha256:
        raise BlenderHumanError(f"Template SHA-256 mismatch: {actual_template_sha} != {expected_sha256}")
    actual_source_sha = sha256_file(source_body)
    if expected_source_body_sha256 is not None:
        _validate_sha(expected_source_body_sha256, "expected_source_body_sha256")
        if actual_source_sha != expected_source_body_sha256:
            raise BlenderHumanError(f"Source body SHA-256 mismatch: {actual_source_sha} != {expected_source_body_sha256}")
    editable_bones = list(editable_bones or ["elbow.L"])
    if not editable_bones or len(set(editable_bones)) != len(editable_bones):
        raise BlenderHumanError("editable_bones must be non-empty unique joint names")
    for bone in editable_bones:
        if bone not in JOINT_NAMES or JOINT_NAMES.index(bone) == 0:
            raise BlenderHumanError(f"Invalid editable bone: {bone!r}")
    rotations = axis_angle_to_matrix(torch.as_tensor(pose, dtype=torch.float32)).numpy()
    output_dir = Path(output_dir)
    planned = ("posed_body.blend", "native_rotations.npz", "build_pose_request.json",
               "build_pose_receipt.json", "build_pose_blender.log", "export_receipt.json")
    output_dir, _ = _safe_output_dir(output_dir, planned, (source_body, template))
    output_dir.mkdir(parents=True, exist_ok=True)
    parameters = output_dir / "native_rotations.npz"
    with open(parameters, "xb") as stream:
        np.savez_compressed(stream, rotations=rotations, translation=np.asarray(translation, dtype=np.float32))
    config = {
        "body": str(source_body.resolve()), "template": str(template.resolve()), "parameters": str(parameters.resolve()),
        "joint_order": list(JOINT_NAMES), "model_to_furniture": MODEL_TO_CHAIR.tolist(),
        "expected_binding": expected_binding, "template_sha256": actual_template_sha,
        "source_body_sha256": actual_source_sha, "editable_bones": editable_bones,
    }
    receipt = _run_worker(blender, worker or DEFAULT_WORKER, "build_pose", config, output_dir, timeout=timeout)
    export = _read_json(output_dir / "export_receipt.json")
    if not binding_matches(export.get("binding"), expected_binding):
        raise BlenderHumanError("Exported pose altered bound human identity")
    body_path = output_dir / "posed_body.blend"
    if not body_path.is_file() or sha256_file(body_path) != export["body_sha256"]:
        raise BlenderHumanError("Exported blend receipt hash mismatch")
    return {"body": str(body_path), "body_sha256": export["body_sha256"], "export_receipt": export, "worker": receipt}


def verify_posed_body(blender, body_blend, output_dir, expected, *, edit_degrees=EDIT_DEGREES,
                      cad_mesh=None, expected_binding=None, fault=None, worker=None, timeout=180,
                      editable_bones=None):
    body_blend = Path(body_blend)
    _check_no_link_path(body_blend)
    if not body_blend.is_file():
        raise BlenderHumanError(f"Missing bound human body: {body_blend}")
    if not _binding_structure_valid(expected_binding):
        raise BlenderHumanError("expected_binding must be complete and valid")
    if not isinstance(expected, dict) or not all(k in expected for k in ("before", "edited", "restored")):
        raise BlenderHumanError("Expected geometry must contain before/edited/restored")
    for phase in ("before", "edited", "restored"):
        for field, shape in (("vertices", (10475, 3)), ("joints", (55, 3))):
            arr = np.asarray(expected[phase][field], dtype=float)
            if arr.shape != shape or not np.isfinite(arr).all():
                raise BlenderHumanError(f"Invalid expected {phase}.{field}")
    expected_root = np.asarray(expected.get("root", np.eye(4)), dtype=float)
    if expected_root.shape != (4, 4) or not np.isfinite(expected_root).all():
        raise BlenderHumanError("Invalid expected root")
    if cad_mesh is not None:
        cad_mesh = Path(cad_mesh)
        _check_no_link_path(cad_mesh)
        if not cad_mesh.is_file():
            raise BlenderHumanError(f"Missing CAD mesh: {cad_mesh}")
    editable_bones = list(editable_bones or ["elbow.L"])
    if not editable_bones or len(set(editable_bones)) != len(editable_bones):
        raise BlenderHumanError("editable_bones must be non-empty unique joint names")
    for bone in editable_bones:
        if bone not in JOINT_NAMES or JOINT_NAMES.index(bone) == 0:
            raise BlenderHumanError(f"Invalid editable bone: {bone!r}")
    output_dir = Path(output_dir)
    planned = ("reloaded_geometry.npz", "blender_readback.json", "reload_report.json", "verify_pose_request.json",
               "verify_pose_receipt.json", "verify_pose_blender.log")
    forbidden = [body_blend] + ([cad_mesh] if cad_mesh is not None else [])
    output_dir, _ = _safe_output_dir(output_dir, planned, forbidden)
    worker = worker or DEFAULT_WORKER
    config = {
        "body": str(body_blend.resolve()), "joint_order": list(JOINT_NAMES),
        "edit_degrees": float(edit_degrees), "cad_mesh": str(cad_mesh.resolve()) if cad_mesh is not None else None,
        "fault": fault, "expected_binding": expected_binding, "editable_bones": editable_bones,
        "edits": [{"name": "left_elbow", "bone": "elbow.L", "joint_index": 18,
                   "axis": [1, 0, 0], "angle_deg": float(edit_degrees)}],
    }
    receipt = _run_worker(blender, worker, "verify_pose", config, output_dir, timeout=timeout)
    readback = _read_json(output_dir / "blender_readback.json")
    passed = bool(readback["armature_binding_intact"])
    passed = passed and binding_matches(readback.get("binding"), expected_binding)
    if readback.get("cad_max_error_mm") is not None:
        passed = passed and readback["cad_max_error_mm"] <= THRESHOLD_MM
    phases = {}
    with np.load(output_dir / "reloaded_geometry.npz", allow_pickle=False) as samples:
        for phase in ("before", "edited", "restored"):
            target = expected[phase]
            metrics = {field: _position_error(samples[f"left_elbow_{phase}_{field}"], target[field])
                       for field in ("vertices", "joints")}
            metrics["joints"]["worst_bone"] = JOINT_NAMES[metrics["joints"]["worst_index"]]
            measured_root = samples[f"left_elbow_{phase}_root"]
            metrics["root_translation_mm"] = float(np.linalg.norm(measured_root[:3, 3] - expected_root[:3, 3]) * 1000.0)
            metrics["root_rotation_matrix_max_error"] = float(np.abs(measured_root[:3, :3] - expected_root[:3, :3]).max())
            phases[phase] = metrics
            passed = (passed and metrics["vertices"]["max_mm"] <= THRESHOLD_MM
                      and metrics["joints"]["max_mm"] <= THRESHOLD_MM
                      and metrics["root_translation_mm"] <= THRESHOLD_MM
                      and metrics["root_rotation_matrix_max_error"] <= ROOT_ROTATION_MAX_ERROR)
        joints_shift = 1000.0 * np.linalg.norm(samples["left_elbow_edited_joints"] - samples["left_elbow_before_joints"], axis=1)
        left_wrist = float(joints_shift[20])
        stable = (float(joints_shift[0]), float(joints_shift[21]))
        moved = np.linalg.norm(samples["left_elbow_edited_vertices"] - samples["left_elbow_before_vertices"], axis=1) * 1000.0
        max_skin = float(moved.max())
    passed = passed and left_wrist > 1.0 and max_skin > 1.0 and max(stable) <= THRESHOLD_MM
    report = {
        "status": "pass" if passed else "reload_mismatch", "threshold_mm": THRESHOLD_MM,
        "root_rotation_matrix_max_error_limit": ROOT_ROTATION_MAX_ERROR,
        "phases": phases, "binding_match": binding_matches(readback.get("binding"), expected_binding),
        "armature_binding_intact": bool(readback["armature_binding_intact"]),
        "cad_max_error_mm": readback.get("cad_max_error_mm"), "edit_degrees": float(edit_degrees),
        "edit_left_wrist_motion_mm": left_wrist, "edit_skin_max_motion_mm": max_skin,
        "edit_pelvis_motion_mm": stable[0], "edit_right_wrist_motion_mm": stable[1],
        "corrective_values_after_edit": readback["corrective_values_after_edit"],
        "blender_version": readback["blender_version"], "bone_count": readback["bone_count"],
        "skin_vertices": readback["skin_vertices"], "skin_triangles": readback["skin_triangles"],
        "vertex_groups": readback["vertex_groups"], "armature_scale": readback["armature_scale"],
        "driven_correctives": readback["driven_correctives"], "worker": receipt, "diagnostic_fault": fault,
    }
    _write_json(output_dir / "reload_report.json", report)
    return report


def _validate_edit_specs(edits, rest_bases, editable_bones):
    if not isinstance(edits, list) or not edits:
        raise BlenderHumanError("edits must be a non-empty list")
    names = set()
    parsed = []
    for item in edits:
        if not isinstance(item, dict):
            raise BlenderHumanError("Each edit must be an object")
        name = item.get("name")
        if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_]+", name) or name in names:
            raise BlenderHumanError("Edit names must be unique simple identifiers")
        names.add(name)
        bone = item.get("bone")
        if bone not in JOINT_NAMES or bone not in editable_bones:
            raise BlenderHumanError(f"Edit bone is not registered as editable: {bone!r}")
        joint_index = item.get("joint_index")
        if isinstance(joint_index, (bool, np.bool_)) or not isinstance(joint_index, (int, np.integer)) or int(joint_index) != JOINT_NAMES.index(bone):
            raise BlenderHumanError("Edit joint_index must match the registered joint name")
        axis = np.asarray(item.get("axis", (1, 0, 0)), dtype=float)
        if axis.shape != (3,) or not np.isfinite(axis).all() or not np.linalg.norm(axis) > 0:
            raise BlenderHumanError("Edit axis must be finite non-zero 3-vector")
        angle = item.get("angle_deg")
        if angle is None or isinstance(angle, bool) or not np.isfinite(float(angle)):
            raise BlenderHumanError("Edit angle_deg must be finite")
        if bone not in rest_bases:
            raise BlenderHumanError(f"Missing rest basis for editable bone: {bone}")
        basis = np.asarray(rest_bases[bone], dtype=float)
        if basis.shape != (3, 3) or not np.isfinite(basis).all():
            raise BlenderHumanError("Rest basis must be a finite 3x3 matrix")
        parsed.append({"name": name, "bone": bone, "joint_index": int(joint_index),
                       "axis": axis.tolist(), "angle_deg": float(angle), "rest_basis": basis})
    return parsed


def verify_pose_edits(blender, body_blend, output_dir, manifest, template_path, pose, translation, *,
                      edits, cad_mesh=None, expected_body_sha256=None, worker=None, timeout=180, body=None):
    manifest = validate_bound_manifest(manifest)
    binding = manifest["binding"]
    validate_binding(binding)
    body_blend = Path(body_blend)
    template_path = Path(template_path)
    _check_no_link_path(body_blend)
    _check_no_link_path(template_path)
    if not body_blend.is_file() or not template_path.is_file():
        raise BlenderHumanError("Missing bound human body or template")
    actual_body_sha = sha256_file(body_blend)
    if expected_body_sha256 is not None:
        _validate_sha(expected_body_sha256, "expected_body_sha256")
        if actual_body_sha != expected_body_sha256:
            raise BlenderHumanError(f"Bound body SHA-256 mismatch: {actual_body_sha} != {expected_body_sha256}")
    elif isinstance(manifest.get("assets"), dict) and "body" in manifest["assets"]:
        if actual_body_sha != manifest["assets"]["body"].get("sha256"):
            raise BlenderHumanError("Bound body SHA-256 differs from manifest body asset")
    pose = validate_pose(pose)
    translation = validate_translation(translation)
    editable_bones = manifest.get("dynamic_corrective_bones", ["elbow.L"])
    if not isinstance(editable_bones, list) or not editable_bones or len(set(editable_bones)) != len(editable_bones):
        raise BlenderHumanError("Invalid manifest dynamic_corrective_bones")
    for bone in editable_bones:
        if bone not in JOINT_NAMES or JOINT_NAMES.index(bone) == 0:
            raise BlenderHumanError(f"Invalid registered editable bone: {bone!r}")
    rest_bases = manifest.get("editable_rest_bases")
    if rest_bases is None:
        rest_bases = {}
        if "left_elbow_rest_basis" in manifest:
            rest_bases["elbow.L"] = manifest["left_elbow_rest_basis"]
    if not isinstance(rest_bases, dict):
        raise BlenderHumanError("Invalid rest basis registry")
    parsed = _validate_edit_specs(edits, rest_bases, editable_bones)
    if cad_mesh is not None:
        cad_mesh = Path(cad_mesh)
        _check_no_link_path(cad_mesh)
        if not cad_mesh.is_file():
            raise BlenderHumanError(f"Missing CAD mesh: {cad_mesh}")
    output_dir = Path(output_dir)
    planned = ("reloaded_geometry.npz", "blender_readback.json", "blender_hand_edit_roundtrip.json", "verify_pose_request.json",
               "verify_pose_receipt.json", "verify_pose_blender.log")
    forbidden = [body_blend, template_path] + ([cad_mesh] if cad_mesh is not None else [])
    output_dir, _ = _safe_output_dir(output_dir, planned, forbidden)
    placement = np.asarray(manifest["furniture_from_source_world"], dtype=float)
    expected_root = np.asarray(manifest["furniture_from_armature"], dtype=float)
    if body is None:
        body = BodyModel(template_path, expected_sha256=manifest.get("assets", {}).get("template", {}).get("sha256"))
    with np.load(template_path, allow_pickle=False) as source:
        weights = np.asarray(source["weights"])
    initial = forward_expected(body, pose, translation, placement)
    expected = {}
    for item in parsed:
        edited_pose = edited_pose_for_bone(pose, item["rest_basis"], item["joint_index"],
                                           axis=item["axis"], degrees=item["angle_deg"])
        expected[item["name"]] = {
            "before": initial,
            "edited": forward_expected(body, edited_pose, translation, placement),
            "restored": initial,
        }
    config = {
        "body": str(body_blend.resolve()), "joint_order": list(JOINT_NAMES),
        "cad_mesh": str(cad_mesh.resolve()) if cad_mesh is not None else None,
        "fault": None, "expected_binding": binding, "editable_bones": editable_bones,
        "edits": [{k: item[k] for k in ("name", "bone", "joint_index", "axis", "angle_deg")} for item in parsed],
    }
    receipt = _run_worker(blender, worker or DEFAULT_WORKER, "verify_pose", config, output_dir, timeout=timeout)
    readback = _read_json(output_dir / "blender_readback.json")
    passed = bool(readback["armature_binding_intact"]) and binding_matches(readback.get("binding"), binding)
    if readback.get("cad_max_error_mm") is not None:
        passed = passed and readback["cad_max_error_mm"] <= THRESHOLD_MM
    if readback.get("driven_correctives") != 9 * len(editable_bones):
        passed = False
    results = {}
    with np.load(output_dir / "reloaded_geometry.npz", allow_pickle=False) as samples:
        for item in parsed:
            name = item["name"]
            phases = {}
            for phase in ("before", "edited", "restored"):
                metrics = {field: _position_error(samples[f"{name}_{phase}_{field}"], expected[name][phase][field])
                           for field in ("vertices", "joints")}
                metrics["joints"]["worst_bone"] = JOINT_NAMES[metrics["joints"]["worst_index"]]
                measured_root = samples[f"{name}_{phase}_root"]
                metrics["root_translation_mm"] = float(np.linalg.norm(measured_root[:3, 3] - expected_root[:3, 3]) * 1000.0)
                metrics["root_rotation_matrix_max_error"] = float(np.abs(measured_root[:3, :3] - expected_root[:3, :3]).max())
                phases[phase] = metrics
                passed = (passed and metrics["vertices"]["max_mm"] <= THRESHOLD_MM
                          and metrics["joints"]["max_mm"] <= THRESHOLD_MM
                          and metrics["root_translation_mm"] <= THRESHOLD_MM
                          and metrics["root_rotation_matrix_max_error"] <= ROOT_ROTATION_MAX_ERROR)
            j = item["joint_index"]
            target_mask = weights[:, j] > 0.1
            if not target_mask.any():
                passed = False
            moved = np.linalg.norm(samples[f"{name}_edited_vertices"] - samples[f"{name}_before_vertices"], axis=1) * 1000.0
            target_motion = float(moved[target_mask].max()) if target_mask.any() else 0.0
            pelvis_mask = weights[:, 0] > 0.5
            pelvis_motion = float(moved[pelvis_mask].max()) if pelvis_mask.any() else 0.0
            opposite = 40 if j < 40 else 25
            opposite_mask = weights[:, opposite] > 0.1
            opposite_motion = float(moved[opposite_mask].max()) if opposite_mask.any() else 0.0
            joints_delta = 1000.0 * np.linalg.norm(samples[f"{name}_edited_joints"] - samples[f"{name}_before_joints"], axis=1)
            wrist_joint = 20 if j < 40 else 21
            wrist_motion = float(joints_delta[wrist_joint])
            restore_diff = float(np.max(np.abs(samples[f"{name}_restored_vertices"] - samples[f"{name}_before_vertices"])) * 1000.0)
            passed = passed and target_motion > 1.0 and pelvis_motion <= THRESHOLD_MM and opposite_motion <= THRESHOLD_MM
            if item["bone"] == "elbow.L":
                passed = passed and wrist_motion > 1.0 and float(joints_delta[21]) <= THRESHOLD_MM
            results[name] = {
                "bone": item["bone"], "joint_index": j, "axis": item["axis"], "angle_deg": item["angle_deg"],
                "phases": phases, "target_region_skin_max_motion_mm": target_motion,
                "skin_max_motion_mm": float(moved.max()), "pelvis_motion_mm": pelvis_motion,
                "opposite_hand_motion_mm": opposite_motion, "wrist_joint_motion_mm": wrist_motion,
                "restore_max_vertex_difference_mm": restore_diff,
                "edit_readback": readback.get("edits", {}).get(name, {}),
            }
    report = {
        "status": "pass" if passed else "reload_mismatch", "threshold_mm": THRESHOLD_MM,
        "root_rotation_matrix_max_error_limit": ROOT_ROTATION_MAX_ERROR,
        "binding_match": binding_matches(readback.get("binding"), binding),
        "armature_binding_intact": bool(readback["armature_binding_intact"]),
        "cad_max_error_mm": readback.get("cad_max_error_mm"),
        "editable_bones": list(editable_bones), "edit_results": results,
        "driven_correctives": readback.get("driven_correctives"),
        "corrective_values_after_edit": readback.get("corrective_values_after_edit"),
        "blender_version": readback.get("blender_version"), "bone_count": readback.get("bone_count"),
        "skin_vertices": readback.get("skin_vertices"), "skin_triangles": readback.get("skin_triangles"),
        "vertex_groups": readback.get("vertex_groups"), "armature_scale": readback.get("armature_scale"),
        "worker": receipt, "body_sha256": actual_body_sha,
    }
    _write_json(output_dir / "blender_hand_edit_roundtrip.json", report)
    return report


__all__ = [
    "DEFAULT_WORKER", "THRESHOLD_MM", "ROOT_ROTATION_MAX_ERROR", "EDIT_DEGREES", "BlenderHumanError",
    "sha256_file", "validate_binding", "binding_matches", "validate_bound_manifest", "verify_manifest_assets",
    "edited_pose", "edited_pose_for_bone", "forward_expected", "expected_geometry", "export_posed_body",
    "verify_posed_body", "verify_pose_edits",
]
