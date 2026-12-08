"""Run the frozen B2 v1 policy against sealed B1 and M1 artifacts."""

from hashlib import sha256 as sha256_bytes
import json
from pathlib import Path
from shutil import copyfile
import sys
from time import perf_counter

import numpy as np

from azimuth.body import BodyModel, load_pose, save_pose
from video_guided_pose.asset_contract import sha256
from video_guided_pose.assets.roundtrip import forward, read_json, write_json

from .b1_runtime import _load_scene, load_runtime_fitter, runtime_policy, validate_native


POLICY_PATH = Path(__file__).with_name("b2_v1_policy.json")
POLICY_SHA256 = '2934fe7ed3b6cc3dab3fc8bc9d56c00aadaa21cf5e8614635b4482c16ea9a35b'


def _read_policy(path):
    # Verify the committed LF bytes even when Git checks the file out as CRLF.
    payload = path.read_bytes().replace(b"\r\n", b"\n")
    if sha256_bytes(payload).hexdigest() != POLICY_SHA256:
        raise ValueError("B2 runtime policy seal mismatch")
    return json.loads(payload)


def _read_views(runtime, receipt):
    path = runtime/"views.json"
    if not path.is_file():
        return {}, "missing_views"
    if sha256(path) != receipt["seal"].get("views.json"):
        raise ValueError("B2 hand observation seal mismatch")
    views = read_json(path)
    if not views.get("observed") or not views.get("triangulation", {}).get("points"):
        return {}, "missing_hand_observations"
    return views, "sealed_views"


def _skip(reason):
    side = dict(palm_obs_valid=False, angle_limit_deg=10, angle_limit_hit=False,
                triggered=False, b2_applied=False, b2_fallback_reason=reason, baseline=None, result=None)
    return dict(b2_applied=False, b2_fallback_reason=reason,
                sides={name: dict(side) for name in ("left", "right")})


def apply_runtime(runtime, b1_output, output, receipt):
    """Emit the B2 pose, geometry and custody receipt after B1 has completed."""
    started = perf_counter()
    b1_receipt_path = b1_output/"receipt.json"
    b1 = read_json(b1_receipt_path)
    m1_path = runtime/"baseline.npz"
    b1_path, b1_geometry = b1_output/"pose.npz", b1_output/"geometry.npz"
    m1_hash, b1_hash, geometry_hash = map(sha256, (m1_path, b1_path, b1_geometry))
    if (m1_hash, b1_hash, geometry_hash) != (
            b1["baseline_sha256"], b1["pose_sha256"], b1["geometry_sha256"]):
        raise ValueError("B2 M1/B1 artifact seal mismatch")
    m1_q, m1_t = load_pose(m1_path)
    q, t = load_pose(b1_path)
    validate_native(m1_q, m1_t)
    validate_native(q, t)
    policy = _read_policy(POLICY_PATH)
    views, observations = _read_views(runtime, receipt)
    limits = {int(key): np.deg2rad([axes[axis] for axis in "xyz"])
              for key, axes in policy["component_limits_deg"].items()}
    b1_policy, _ = runtime_policy()
    from .b2_physics import HandBodyCollision, refine, single_thread_cpu

    with single_thread_cpu():
        body = BodyModel(Path(receipt["inputs"]["template"]))
        scene = _load_scene(body, receipt["inputs"])
        if scene is None:
            q2, t2, details = q, t, _skip("invalid_cad_topology")
            solve_start = perf_counter()
        else:
            cameras, fitter = load_runtime_fitter(runtime, receipt["quality"], body, scene)
            solve_start = perf_counter()
            q2, t2, details = refine(scene, HandBodyCollision(body), q, t, m1_q, m1_t, fitter,
                                     views, {camera.id: camera for camera in cameras}, limits,
                                     policy["settings"], b1_policy, policy["joint_limits_sha256"])
        validate_native(q2, t2)
        solved = perf_counter()
        output.mkdir(exist_ok=False)
        pose_path, geometry_path = output/"pose.npz", output/"geometry.npz"
        if details["b2_applied"]:
            geometry = forward(body, q2, t2, np.eye(4))
            save_pose(pose_path, q2, t2)
            np.savez_compressed(geometry_path, **geometry, faces=body.faces, q_native=q2, t_native_m=t2)
        else:
            copyfile(b1_path, pose_path)
            copyfile(b1_geometry, geometry_path)

    with np.load(geometry_path, allow_pickle=False) as pack:
        validate_native(pack["q_native"], pack["t_native_m"])
        if (pack["vertices"].shape != (10475, 3) or pack["joints"].shape != (55, 3)
                or not all(np.isfinite(pack[k]).all() for k in ("vertices", "joints"))
                or not np.array_equal(pack["q_native"], q2) or not np.array_equal(pack["t_native_m"], t2)):
            raise ValueError("B2 recorded mesh is inconsistent with its native pose")
        lowest_z = float(pack["vertices"][:, 2].min())
    details.update(physics_policy="b1_b2", selected_branch=receipt["contour"]["selected_branch"],
                   hand_observation_source=observations, policy_sha256=POLICY_SHA256,
                   protocol_sha256=policy["protocol_sha256"], joint_limits_sha256=policy["joint_limits_sha256"],
                   m1_pose_sha256=m1_hash, b1_pose_sha256=b1_hash, b1_geometry_sha256=geometry_hash,
                   b1_receipt_sha256=sha256(b1_receipt_path),
                   pose_sha256=sha256(pose_path), geometry_sha256=sha256(geometry_path), lowest_z_m=lowest_z,
                   native_forward=dict(dtype="float32", pose_shape=[55,3], translation_shape=[3],
                                       joint_count=55, vertex_count=10475),
                   legacy_imports=sorted(name for name in sys.modules if name=="interaction_generation"
                                         or name.startswith("interaction_generation.")),
                   timings_s=dict(prepare=solve_start-started, solve=solved-solve_start,
                                  forward_and_serialize=perf_counter()-solved))
    write_json(output/"receipt.json", details)
    return details
