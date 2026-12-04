"""Write an authenticated absolute pose into the verified local E1 binding."""

import argparse
from pathlib import Path
import shutil

import numpy as np
import torch

from azimuth.body import MODEL_TO_CHAIR, axis_angle_to_matrix, load_pose
from ..asset_contract import BONE_NAMES, asset_identity, sha256, validate_manifest
from ..camera.media import checked_run, require_inputs
from .roundtrip import position_error, read_json, verify, write_json


def export_bound_pose(manifest_path, cad, template, blender, pose_path, geometry_path, out,
                      *, identity, comparison, reopen=True):
    """Keep pose source and Blender world transform ownership explicit."""
    manifest = require_inputs(manifest_path, cad, template)
    source = manifest_path.parent / manifest["assets"]["body"]["filename"]
    pose, translation = load_pose(pose_path)
    if geometry_path is not None:
        with np.load(geometry_path, allow_pickle=False) as geometry:
            if not np.array_equal(pose, geometry["q_native"]) or not np.array_equal(translation, geometry["t_native_m"]):
                raise ValueError("Sealed mesh and native pose disagree")
    parameters = out / "native_rotations.npz"
    np.savez_compressed(parameters, rotations=axis_angle_to_matrix(torch.from_numpy(pose)).numpy(),
                        translation=translation)
    request = out / "export_request.json"
    write_json(request, dict(body=str(source), template=str(template), parameters=str(parameters),
                            joint_order=BONE_NAMES, model_to_furniture=MODEL_TO_CHAIR.tolist()))
    checked_run([blender, "-b", "--factory-startup", "--disable-autoexec", "-t", "4",
                 "--python-exit-code", "1", "-P", Path(__file__).with_name("g1_blender.py"),
                 "--", request, out], out, "export", timeout=180)
    proof = read_json(out / "g1_binding.json")
    if proof["binding"] != manifest["binding"]:
        raise ValueError("Pose export changed the E1 binding")
    root = np.eye(4)
    root[:3, 3] = MODEL_TO_CHAIR @ translation
    if not np.allclose(proof["root"], root, rtol=0, atol=1e-6):
        raise ValueError("Export did not assign furniture root translation exactly once")
    shutil.copyfile(pose_path, out / "reference_pose.npz")
    slug = "g1" if identity == "F2_G1_handoff" else "l4"
    manifest["assets"].update(
        source_body=asset_identity(source, "e1_verified_binding"),
        source_pose=asset_identity(pose_path, "sealed_g1_coarse_pose" if slug == "g1" else slug + "_native_pose"),
        body=asset_identity(out / "posed_body.blend", slug + "_bound_pose"),
        reference_pose=asset_identity(out / "reference_pose.npz", slug + "_pose_reference"))
    manifest.update(case_id=identity, furniture_from_source_world=np.eye(4).tolist(),
                    source_world_from_armature=root.tolist(), furniture_from_armature=root.tolist(),
                    left_elbow_rest_basis=proof["left_elbow_rest_basis"],
                    source_reference_comparison={"comparison": comparison},
                    e1_binding_asset_sha256=sha256(source))
    metadata = out / "asset_manifest.json"
    write_json(metadata, validate_manifest(manifest))
    if not reopen:
        return metadata, None, None
    reload = verify(blender, metadata, cad, template, out, [])
    direct = None
    if geometry_path is not None:
        with (np.load(out / "reloaded_geometry.npz", allow_pickle=False) as readback,
              np.load(geometry_path, allow_pickle=False) as target):
            direct = {name: position_error(readback[f"before_{name}"], target[name])
                      for name in ("vertices", "joints")}
        if any(item["max_mm"] > 1. for item in direct.values()):
            raise ValueError("Blender export differs from the sealed predicted mesh")
    return metadata, reload, direct


def main(argv):
    from ..model.predict import load_asset_paths

    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("prediction", "assets", "output"):
        parser.add_argument(f"--{name}", required=True, type=lambda value: Path(value).resolve())
    args = parser.parse_args(argv)
    assets = load_asset_paths(args.assets, ("manifest", "cad", "template", "blender"))
    summary = read_json(args.prediction)
    folder = args.prediction.parent
    pose, geometry = folder / "pose.npz", folder / "geometry.npz"
    if (summary["schema"] != "azimuth-l4-prediction/1" or sha256(pose) != summary["pose_sha256"]
            or sha256(geometry) != summary["geometry_sha256"]
            or sha256(assets["cad"]) != summary["cad_sha256"]
            or sha256(assets["template"]) != summary["template_sha256"]):
        raise ValueError("The model prediction and asset identities must be sealed")
    args.output.mkdir(parents=True, exist_ok=False)
    _, receipt, direct = export_bound_pose(assets["manifest"], assets["cad"], assets["template"],
                                           assets["blender"], pose, geometry, args.output,
                                           identity="L4_model_prediction", comparison="sealed N1 prediction")
    write_json(args.output / "pose_readback.json", dict(status="pass", prediction_sha256=sha256(args.prediction),
                                                       export_vs_prediction=direct, elbow_reopen=receipt))
    return 0
