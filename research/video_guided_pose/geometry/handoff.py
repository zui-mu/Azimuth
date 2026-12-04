"""Lock the E3 G1 result, audit distal landmarks, and deliver the same posed rig."""

import argparse
from pathlib import Path
import shutil
import sys

import numpy as np
import torch

from azimuth.body import MODEL_TO_CHAIR, axis_angle_to_matrix, load_pose
from ..asset_contract import BONE_NAMES, asset_identity, sha256, validate_manifest
from ..assets.roundtrip import position_error, read_json, read_table_obj, verify, write_json
from ..camera.media import checked_run, require_inputs
from .distal import diagnose


def main(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("e3", "manifest", "cad", "template", "blender", "output"):
        parser.add_argument("--" + name, required=True, type=lambda value: Path(value).resolve())
    args = parser.parse_args(argv)
    torch.set_num_threads(2)
    e3, out = args.e3, args.output
    out.mkdir(parents=True, exist_ok=False)
    manifest = require_inputs(args.manifest, args.cad, args.template)
    src_body = args.manifest.parent / manifest["assets"]["body"]["filename"]
    pose_path = e3 / "G1/coarse_pose.npz"
    geometry_path = e3 / "G1/coarse_geometry.npz"
    observations = e3 / "g1_input/observations.json"
    receipt = read_json(e3 / "G1/fit.json")
    scores = read_json(e3 / "e3_verification.json")
    if (receipt["status"] != "fit" or scores["status"] != "pass"
            or read_json(e3 / "G1/pose_readback.json")["status"] != "pass"
            or sha256(pose_path) != receipt["coarse_pose_sha256"]
            or sha256(observations) != receipt["observations_sha256"]
            or sha256(args.template) != receipt["template_sha256"]):
        raise ValueError("Expected the frozen, independently reopened G1 receipt")
    locked = {str(path): sha256(path) for path in (pose_path, geometry_path, observations, src_body)}
    write_json(out / "protocol.json", {"locked": locked, "e1_manifest_sha256": sha256(args.manifest),
               "command": [sys.executable, "-B", "-m", "video_guided_pose", "geometry-handoff", *argv]})
    vertices, faces = read_table_obj(args.cad)
    with np.load(e3 / "scoring/truth_geometry.npz", allow_pickle=False) as truth:
        evidence = diagnose(read_json(observations), truth, vertices, faces)
    write_json(out / "distal_evidence.json", evidence)

    pose, translation = load_pose(pose_path)
    with np.load(geometry_path, allow_pickle=False) as original:
        if not np.array_equal(pose, original["q_native"]) or not np.array_equal(translation, original["t_native_m"]):
            raise ValueError("G1 mesh and pose source disagree")
    parameters = out / "native_rotations.npz"
    np.savez_compressed(parameters, rotations=axis_angle_to_matrix(torch.from_numpy(pose)).numpy(),
                        translation=translation)
    path = out / "export_request.json"
    write_json(path, {"body": str(src_body), "template": str(args.template), "parameters": str(parameters),
                      "joint_order": BONE_NAMES, "model_to_furniture": MODEL_TO_CHAIR.tolist()})
    worker = Path(__file__).resolve().parents[1] / "assets/g1_blender.py"
    checked_run([args.blender, "-b", "--factory-startup", "--disable-autoexec", "-t", "4",
                 "--python-exit-code", "1", "-P", worker, "--", path, out], out, "export", timeout=180)
    proof = read_json(out / "g1_binding.json")
    if proof["binding"] != manifest["binding"]:
        raise ValueError("E1 and G1 binding signatures disagree")
    root = np.eye(4)
    root[:3, 3] = MODEL_TO_CHAIR @ translation
    if not np.allclose(proof["root"], root, rtol=0, atol=1e-6):
        raise ValueError("G1 export did not assign root translation exactly once")
    shutil.copyfile(pose_path, out / "reference_pose.npz")
    manifest["assets"].update(source_body=asset_identity(src_body, "e1_verified_binding"),
                             source_pose=asset_identity(pose_path, "sealed_g1_coarse_pose"),
                             body=asset_identity(out / "posed_body.blend", "g1_bound_pose"),
                             reference_pose=asset_identity(out / "reference_pose.npz", "g1_pose_reference"))
    manifest.update(case_id="F2_G1_handoff", furniture_from_source_world=np.eye(4).tolist(),
                    source_world_from_armature=root.tolist(), furniture_from_armature=root.tolist(),
                    left_elbow_rest_basis=proof["left_elbow_rest_basis"],
                    source_reference_comparison={"comparison": "sealed G1 from E3"},
                    e1_binding_asset_sha256=sha256(src_body))
    metadata = out / "asset_manifest.json"
    write_json(metadata, validate_manifest(manifest))
    reload = verify(args.blender, metadata, args.cad, args.template, out, [])
    with (np.load(out / "reloaded_geometry.npz", allow_pickle=False) as reloaded,
          np.load(geometry_path, allow_pickle=False) as original):
        direct = {field: position_error(reloaded[f"before_{field}"], original[field])
                  for field in ("vertices", "joints")}
    if any(item["max_mm"] > 1. for item in direct.values()) or any(
        sha256(Path(name)) != value for name, value in locked.items()
    ):
        raise ValueError("G1 export differs from the sealed mesh, or an input changed")
    coverage = {key: {"observed": sum(row["status"] == "observed" and row["point_kind"] == key
                                    for row in evidence["points"].values()),
                      "total": sum(row["point_kind"] == key for row in evidence["points"].values())}
                for key in ("joint", "joint_proxy", "surface_proxy", "unmapped")}
    write_json(out / "handoff.json", {"status": "pass", "export_vs_g1": direct, "elbow_reopen": reload,
               "g1_vs_synthetic_truth": scores["scores"]["G1"], "distal_coverage": coverage,
               "palm_orientation": evidence["palms"], "sealed_g1_sha256": sha256(pose_path)})
    print("Editable E3 G1 export and independent elbow readback passed.")
    return 0
