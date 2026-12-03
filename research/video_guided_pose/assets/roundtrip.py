"""Coordinate the E1 Blender workers and score against the native CPU forward model."""

import json
from pathlib import Path
import subprocess
from time import perf_counter

import numpy as np
import torch

from azimuth.body import BodyModel, MODEL_TO_CHAIR, axis_angle_to_matrix, load_pose, save_pose
from ..asset_contract import (
    AXES, BONE_NAMES, ROOT_OWNER, SMPLX_NATIVE_AXES, UNITS, VERSION, AssetError, asset_identity,
    check_identity, placement_matrix, sha256, transform_points, validate_manifest,
)


THRESHOLD_MM = 1.
EDIT_DEGREES = 20.
FAULTS = ("double-root", "swap-axes", "unit-multiplier", "missing-armature", "stale-corrective")
WORKER = Path(__file__).with_name("blender_asset.py")


class ReloadMismatch(ValueError):
    """The saved asset does not match its prescribed geometry or edit response."""


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def read_json(path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise AssetError(f"Cannot load metadata {path}: {error}") from error


def read_table_obj(path):
    vertices, faces = [], []
    for line in path.read_text(encoding="utf-8").splitlines():
        fields = line.partition("#")[0].split()
        if fields[:1] == ["v"]:
            if len(fields) != 4:
                raise AssetError("CAD vertex must contain exactly three coordinates")
            vertices.append([float(x) for x in fields[1:]])
        if fields[:1] == ["f"]:
            if len(fields) != 4:
                raise AssetError("E1 requires original triangular CAD faces")
            faces.append([int(x.split("/")[0])-1 for x in fields[1:]])
    vertices, faces = np.asarray(vertices, dtype=np.float64), np.asarray(faces, dtype=np.int64)
    if (not len(vertices) or not len(faces) or not np.isfinite(vertices).all()
            or faces.min() < 0 or faces.max() >= len(vertices)):
        raise AssetError("Invalid CAD vertices or face indices")
    return vertices, faces


def position_error(actual, expected):
    actual, expected = np.asarray(actual), np.asarray(expected)
    if actual.shape != expected.shape or not np.isfinite(actual).all() or not np.isfinite(expected).all():
        raise ReloadMismatch("Incompatible or non-finite geometry arrays")
    errors = np.linalg.norm(actual - expected, axis=1) * 1000.
    if not len(errors):
        raise ReloadMismatch("Empty geometry comparison")
    return {"count": len(errors), "max_mm": float(errors.max()),
            "p95_mm": float(np.percentile(errors, 95)), "worst_index": int(errors.argmax())}


def run_blender(blender, action, config, output, job_log):
    path = output / f"{action}_request.json"
    write_json(path, config)
    command = [str(blender), "-b", "--factory-startup", "--disable-autoexec", "-t", "4",
               "--python-exit-code", "1", "-P", str(WORKER), "--", action, str(path), str(output)]
    begin = perf_counter()
    with (output / f"{action}_blender.log").open("w", encoding="utf-8") as log:
        try:
            result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=False, timeout=180)
            status = result.returncode
        except subprocess.TimeoutExpired:
            status = 124
    job_log.append(dict(command=command, exit_code=status, seconds=perf_counter()-begin))
    write_json(output / "worker_receipt.json", job_log[-1])
    if status:
        raise ReloadMismatch(f"Blender {action} failed with exit code {status}. See {action}_blender.log.")


def edited_pose(pose, elbow_rest):
    # A Blender-local quaternion post-rotation becomes a native joint-local post-rotation.
    axis_native = MODEL_TO_CHAIR.T @ elbow_rest[:, 0]
    delta = axis_angle_to_matrix(torch.as_tensor(axis_native*np.deg2rad(EDIT_DEGREES), dtype=torch.float32))
    matrix = (axis_angle_to_matrix(torch.from_numpy(pose[18])) @ delta).double().numpy()
    radians = np.arccos(np.clip((np.trace(matrix)-1.)*.5, -1., 1.))
    vector = (matrix - matrix.T)[[2, 0, 1], [1, 2, 0]]
    result = pose.copy()
    result[18] = vector * (.5 if radians < 1e-8 else radians/(2.*np.sin(radians)))
    return result


def forward(body, pose, translation, transform):
    with torch.inference_mode():
        verts, joints = body(torch.from_numpy(pose), torch.from_numpy(translation))
    return {"vertices": transform_points(transform, verts.numpy()),
            "joints": transform_points(transform, joints.numpy())}


def expected_geometry(manifest, pose_path, template):
    pose, translation = load_pose(pose_path)
    body = BodyModel(template)
    if manifest["binding"]["parents"] != [None, *(BONE_NAMES[i] for i in body.parents)]:
        raise AssetError("Blender and template parent tables disagree")
    corrected = edited_pose(pose, np.array(manifest["left_elbow_rest_basis"]))
    placement = manifest["furniture_from_source_world"]
    initial = forward(body, pose, translation, placement)
    edited = forward(body, corrected, translation, placement)
    return {"before": initial, "edited": edited, "restored": initial}


def assess(output, manifest, expected):
    blender = read_json(output / "blender_readback.json")
    phases = {}
    binding_match = blender["armature_binding_intact"] and blender["binding"] == manifest["binding"]
    passed = binding_match and blender["cad_max_error_mm"] <= THRESHOLD_MM
    root = np.asarray(manifest["furniture_from_armature"])
    with np.load(output / "reloaded_geometry.npz", allow_pickle=False) as samples:
        for phase, target in expected.items():
            metrics = {field: position_error(samples[f"{phase}_{field}"], target[field]) for field in target}
            metrics["joints"]["worst_bone"] = BONE_NAMES[metrics["joints"]["worst_index"]]
            measured_root = samples[f"{phase}_root"]
            metrics["root_translation_mm"] = float(np.linalg.norm(measured_root[:3, 3]-root[:3, 3])*1000.)
            metrics["root_rotation_matrix_max_error"] = float(np.abs(measured_root[:3, :3]-root[:3, :3]).max())
            phases[phase] = metrics
            passed &= (all(metrics[field]["max_mm"] <= THRESHOLD_MM for field in ("vertices", "joints"))
                       and metrics["root_translation_mm"] <= THRESHOLD_MM
                       and metrics["root_rotation_matrix_max_error"] <= 2e-6)
        joints_shift = 1000.*np.linalg.norm(samples["edited_joints"]-samples["before_joints"], axis=1)
        left_wrist = float(joints_shift[20])
        stable = (float(joints_shift[0]), float(joints_shift[21]))
        moved_vertices = np.linalg.norm(samples["edited_vertices"]-samples["before_vertices"], axis=1)*1000.
        max_skin_change = float(moved_vertices.max())
    passed &= (left_wrist > 1. and max_skin_change > 1. and max(stable) <= THRESHOLD_MM)
    return {"status": "pass" if passed else "reload_mismatch", "threshold_mm": THRESHOLD_MM,
            "phases": phases, "cad_max_error_mm": blender["cad_max_error_mm"],
            "binding_match": binding_match, "edit_degrees": EDIT_DEGREES,
            "edit_left_wrist_motion_mm": left_wrist, "edit_skin_max_motion_mm": max_skin_change,
            "edit_pelvis_motion_mm": stable[0], "edit_right_wrist_motion_mm": stable[1],
            "corrective_values_after_edit": blender["corrective_values_after_edit"],
            "blender_version": blender["blender_version"]}


def verify(blender, manifest_path, cad, template, output, job_log, *, fault=None, preview=True):
    manifest = validate_manifest(read_json(manifest_path))
    folder = manifest_path.parent
    asset, pose = [folder / manifest["assets"][key]["filename"] for key in ("body", "reference_pose")]
    for path, key in ((cad, "cad"), (template, "template"), (asset, "body"), (pose, "reference_pose")):
        check_identity(path, manifest["assets"][key])
    expected = expected_geometry(manifest, pose, template)
    vertices, faces = read_table_obj(cad)
    cad_mesh = output / "cad_triangles.npz"
    np.savez_compressed(cad_mesh, vertices=vertices, faces=faces)
    run_blender(blender, "verify", dict(body=str(asset), cad_mesh=str(cad_mesh),
               joint_order=BONE_NAMES, preview=preview, fault=fault, edit_degrees=EDIT_DEGREES,
               placement=manifest["furniture_from_source_world"]), output, job_log)
    report = assess(output, manifest, expected)
    report["asset_manifest_sha256"] = sha256(manifest_path)
    report["body_sha256"] = sha256(asset)
    report["raw_cad_sha256"] = sha256(cad)
    if fault:
        report["diagnostic_fault"] = fault
    write_json(output / "reload_report.json", report)
    if report["status"] != "pass":
        raise ReloadMismatch("Rigid placement, binding or edit exceeded its L1 limit")
    return report


def build(blender, body_path, cad, template, pose_path, output, job_log):
    registered = {
        "source_body": asset_identity(body_path, "e1_seated_blend"),
        "source_pose": asset_identity(pose_path, "e1_seated_native_pose"),
        "template": asset_identity(template, "licensed_smplx_neutral"),
        "cad": asset_identity(cad, "e1_table_variant"),
    }
    vertices, _ = read_table_obj(cad)
    if not np.allclose(np.r_[vertices.min(0), vertices.max(0)],
                       [-.465,.23,0.,.465,.835,1.046], atol=2e-6, rtol=0):
        raise AssetError("CAD does not have the registered table_variant envelope in metres")
    pose, translation = load_pose(pose_path)
    placement = placement_matrix()
    run_blender(blender, "build", dict(body=str(body_path), template=str(template),
                joint_order=BONE_NAMES, model_to_furniture=MODEL_TO_CHAIR.tolist(),
                placement=placement.tolist()), output, job_log)
    proof = read_json(output / "source_binding.json")
    with np.load(output / "source_geometry.npz", allow_pickle=False) as raw:
        root = raw["root"]
        rest = raw["elbow_rest"]
        given = forward(BodyModel(template), pose, translation, np.eye(4))
        provenance = {key: position_error(raw[key], points) for key, points in given.items()}
    if any(item["max_mm"] > THRESHOLD_MM for item in provenance.values()):
        raise AssetError("Declared pose/template does not match original Blender body")
    path = output / "reference_pose.npz"
    save_pose(path, pose, translation)
    if not all(np.array_equal(a, b) for a,b in zip(load_pose(path), (pose, translation), strict=True)):
        raise ReloadMismatch("Native pose archive changed values")
    registered["reference_pose"] = asset_identity(path, "e1_output_reference_pose")
    registered["body"] = asset_identity(output / "posed_body.blend", "e1_placed_blend")
    manifest = dict(schema_version=VERSION, case_id="F1_table_variant_seated",
                    asset_type="bound_blend", units=UNITS, axes=AXES, matrix_convention="column_vector",
                    native_axes=SMPLX_NATIVE_AXES,
                    source_policy="locally supplied licensed model and frozen development CAD",
                    ground_z_m=0., uniform_scale=1., root_owner=ROOT_OWNER, joint_order=BONE_NAMES,
                    betas=[0.]*10, binding=proof["binding"], assets=registered,
                    furniture_from_cad=np.eye(4).tolist(), furniture_from_source_world=placement.tolist(),
                    source_world_from_armature=root.tolist(), furniture_from_armature=(placement@root).tolist(),
                    left_elbow_rest_basis=rest.tolist(), dynamic_corrective_bones=["elbow.L"],
                    source_reference_comparison=provenance, reference_pose_values_equal=True,
                    source_cad_bounds_m=[vertices.min(0).tolist(), vertices.max(0).tolist()],
                    cad_frame_witness=dict(vertex_index=0, point_m=vertices[0].tolist(),
                                           right=[1., 0., 0.], forward=[0., 1., 0.]))
    manifest_path = output / "asset_manifest.json"
    write_json(manifest_path, validate_manifest(json.loads(json.dumps(manifest))))
    for key, original in (("source_body", body_path), ("source_pose", pose_path),
                          ("template", template), ("cad", cad)):
        check_identity(original, registered[key])
    return manifest_path
