"""Apply packaged B1 v2 after verified whole-body runtime compilation."""

from pathlib import Path
from shutil import copyfile
import sys
from time import perf_counter

import numpy as np
from PIL import Image
import torch

from azimuth.body import BodyModel, load_pose, save_pose
from azimuth.silhouette import SilhouetteFitter
from video_guided_pose.asset_contract import sha256
from video_guided_pose.assets.roundtrip import forward, read_json, write_json
from video_guided_pose.dataset.l5_contract import surface_regions
from video_guided_pose.observations.keypoints import load_observations


POLICY_PATH = Path(__file__).with_name("b1_v2_policy.json")


def runtime_policy():
    return read_json(POLICY_PATH), sha256(POLICY_PATH)


def validate_native(q, t):
    if any(a.shape != shape or a.dtype != np.float32 or not np.isfinite(a).all()
           for a, shape in ((q, (55, 3)), (t, (3,)))):
        raise ValueError("B1 requires finite native float32 q[55,3] and t[3]")


def _load_scene(body, job):
    from .b1_physics import Scene
    from .cad_exact import OriginalMesh

    v, f, regions = surface_regions(Path(job["cad"]), Path(job["surfaces"]))
    metadata = read_json(Path(job["surfaces"]))
    flip = np.asarray(metadata.get("oriented_flipped_indices", []), dtype=int)
    f[flip] = f[flip, ::-1]
    cad = OriginalMesh(v, f, regions)
    if not cad.closed:
        return None
    if cad.sha256 != metadata["mesh_sha256"] or v[:, 2].min() != 0.:
        raise ValueError("B1 CAD orientation, geometry hash or floor binding differs")
    return Scene(body, cad)


def _fallback(q, t, reason, **details):
    return q, t, dict(b1_applied=False, b1_fallback_reason=reason,
                       projection_applied=False, projection_rejected_reason=None, **details)


def load_runtime_fitter(runtime, quality, body, scene):
    static = runtime/"optics.json"
    work = None
    obs_path = runtime/"observations/observations.json"
    if static.is_file():
        from video_guided_pose.geometry.static_optics import WorkView, camera_from_static_record

        bindings = read_json(static)["bindings"]
        work = [WorkView.create(row["native"]) for row in bindings]
        if (any(view.receipt() != {key:row[key] for key in ("native","work","H")}
                for view,row in zip(work,bindings,strict=True))
                or read_json(obs_path)["cameras"] != [view.work for view in work]):
            raise ValueError("Static optics receipt disagrees with observed cameras")
        cams, *_ = load_observations(obs_path, expected_views=3, camera_reader=camera_from_static_record)
    else:
        cams, *_ = load_observations(obs_path, expected_views=3)
    masks = {}
    for cam in cams:
        if quality[cam.id]["included"]:
            with Image.open(runtime/"masks"/f"{cam.id}.png") as image:
                masks[cam.id] = np.asarray(image.convert("L")) > 0
    fitter = None
    if masks:
        selected = [camera for camera in cams if camera.id in masks]
        cad = (scene.cad.vertices, scene.cad.faces)
        if work is None:
            fitter = SilhouetteFitter(selected, masks, body.faces, cad_mesh=cad)
        else:
            from video_guided_pose.geometry.static_optics import StaticSilhouetteFitter

            fitter = StaticSilhouetteFitter(selected, masks, body.faces, cad, work)
    return cams, fitter


def solve_runtime(runtime, receipt, body, q, t):
    """Run B1 on native pose arrays and runtime evidence. Use one CPU thread."""
    validate_native(q, t)
    quality = receipt["quality"]
    if not any(row["included"] for row in quality.values()):
        return _fallback(q, t, "no_valid_masks")
    try:
        from . import cad_exact
        from .b1_physics import refine
    except (ImportError, OSError) as error:
        return _fallback(q, t, "b1_dependency_unavailable", dependency_error=str(error))
    scene = _load_scene(body, receipt["inputs"])
    if scene is None:
        return _fallback(q, t, "invalid_cad_topology")

    _, fitter = load_runtime_fitter(runtime, quality, body, scene)
    policy, policy_hash = runtime_policy()
    q1, t1, details = refine(scene, q, t, fitter, policy)
    validate_native(q1, t1)
    applied = details["decision"] == "accepted"
    details.update(b1_applied=applied, projection_applied=details["projection_status"] == "applied",
                   b1_fallback_reason=None if applied else "candidate_rejected",
                   policy_sha256=policy_hash, cad_kernel_sha256=sha256(Path(cad_exact.__file__)),
                   cad_kernel_module=cad_exact.__name__, cad_kernel_source=str(Path(cad_exact.__file__).resolve()))
    return q1, t1, details


def apply_runtime(runtime, output, sample, receipt):
    """Apply B1 to the compiler's sealed pose and write a separate artifact."""
    started = perf_counter()
    q, t = sample["q"].numpy(), sample["t"].numpy()
    validate_native(q, t)
    original_path, mesh_path = runtime/"baseline.npz", runtime/"baseline-mesh.npz"
    original = load_pose(original_path)
    if not all(np.array_equal(x, y) for x, y in zip((q, t), original, strict=True)):
        raise ValueError("Runtime encoded pose differs from the sealed baseline")
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        body = BodyModel(Path(receipt['inputs']['template']))
        q1, t1, details = solve_runtime(runtime, receipt, body, q, t)
        validate_native(q1, t1)
        solved = perf_counter()
        output.mkdir(exist_ok=False)
        pose_path, geometry_path = output/"pose.npz", output/"geometry.npz"
        if details["b1_applied"]:
            geometry = forward(body, q1, t1, np.eye(4))
            save_pose(pose_path, q1, t1)
            np.savez_compressed(geometry_path, **geometry, faces=body.faces, q_native=q1, t_native_m=t1)
        else:
            copyfile(original_path, pose_path)
            copyfile(mesh_path, geometry_path)
    finally:
        torch.set_num_threads(previous_threads)
    with np.load(geometry_path, allow_pickle=False) as pack:
        valid_output = (pack["joints"].shape == (55, 3) and pack["vertices"].shape == (10475, 3)
                        and all(np.isfinite(pack[k]).all() for k in ("joints", "vertices"))
                        and np.array_equal(pack["q_native"], q1) and np.array_equal(pack["t_native_m"], t1))
        if not valid_output:
            raise ValueError("B1 recorded mesh is inconsistent with its native pose")
        lowest = float(pack["vertices"][:, 2].min())
    details.update(physics_policy="b1_v2", selected_branch=receipt["contour"]["selected_branch"],
                   baseline_sha256=sha256(original_path), pose_sha256=sha256(pose_path),
                   geometry_sha256=sha256(geometry_path), lowest_z_m=lowest,
                   native_forward=dict(dtype="float32", pose_shape=[55, 3], translation_shape=[3],
                                       joint_count=55, vertex_count=10475),
                   legacy_imports=sorted(n for n in sys.modules if n=="interaction_generation"
                                         or n.startswith("interaction_generation.")),
                   timings_s=dict(prepare_and_solve=solved-started, forward_and_serialize=perf_counter()-solved))
    write_json(output/"receipt.json", details)
    return details
