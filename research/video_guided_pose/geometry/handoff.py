"""Lock the E3 G1 result, audit distal landmarks, and deliver the same posed rig."""

import argparse
from pathlib import Path
import sys

import numpy as np
import torch

from ..asset_contract import sha256
from ..assets.posed import export_bound_pose
from ..assets.roundtrip import read_json, read_table_obj, write_json
from ..camera.media import require_inputs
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

    _, reload, direct = export_bound_pose(args.manifest, args.cad, args.template, args.blender,
                                          pose_path, geometry_path, out, identity="F2_G1_handoff",
                                          comparison="sealed G1 from E3")
    if any(sha256(Path(name)) != value for name, value in locked.items()):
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
