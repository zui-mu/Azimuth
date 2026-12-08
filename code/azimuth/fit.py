"""Fit the neutral SMPL-X skeleton to calibrated image observations."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .case import load_cameras, read_json, write_json
from .evaluate import draw_comparison, summarize
from .reconstruct import triangulate_observations


def image_targets(camera_ids, views, triangulated, joint_map, joint_weights=None):
    rows = []
    for c, camera_id in enumerate(camera_ids):
        for name, item in views[camera_id].items():
            if name not in joint_map or not item["valid"]:
                continue
            support = triangulated.get(name, {}).get("support", [])
            if support and camera_id not in support:
                continue
            # MediaPipe's hip landmarks differ systematically from internal joints.
            by_view = (joint_weights or {}).get(name) or {}
            weight = by_view.get(camera_id, item["visibility"]) * (0.12 if name.endswith("_hip") else 1.0)
            if weight > 0:
                rows.append((c, joint_map[name], item["pixel"], weight))
    return rows


@dataclass
class FittingInputs:
    cameras: list
    camera_indices: object
    joint_indices: object
    pixels: object
    weights: object
    projections: object

    @classmethod
    def from_observations(cls, cameras, observations, triangulated, joint_map, joint_weights=None):
        import torch

        rows = image_targets([c.id for c in cameras], observations["views"], triangulated, joint_map, joint_weights)
        if len(rows) < 6 or len({row[1] for row in rows}) < 4:
            raise ValueError("Need at least six valid observations spanning four joints")
        camera_indices, joint_indices, pixels, weights = zip(*rows)
        return cls(cameras, torch.tensor(camera_indices), torch.tensor(joint_indices),
                   torch.tensor(np.stack(pixels), dtype=torch.float32),
                   torch.tensor(weights, dtype=torch.float32),
                   torch.tensor(np.stack([c.matrix for c in cameras]), dtype=torch.float32))

    def residuals(self, joints):
        import torch

        points = joints[self.joint_indices]
        hom = torch.cat((points, torch.ones_like(points[:, :1])), dim=1)
        uvw = (self.projections[self.camera_indices] @ hom[..., None]).squeeze(-1)
        return uvw[:, :2] / uvw[:, 2:3].clamp_min(0.01) - self.pixels, uvw[:, 2]

    def loss(self, joints):
        import torch

        residual, depth = self.residuals(joints)
        # Pseudo-Huber robust penalty with 8 px scale; retain positive depth.
        squared_error = residual.square().sum(dim=1)
        penalty = 2 * 8**2 * (torch.sqrt(1 + squared_error / 8**2) - 1)
        return (self.weights * penalty).sum() / self.weights.sum() + 10000 * (0.1 - depth).relu().square().mean()


def initial_guess(model, triangulated, joint_map, model_to_chair):
    import torch

    pose = torch.zeros((55, 3), dtype=torch.float32)
    # Generic seated initialization, independent of any reference case.
    degrees = {
        1: (-78, 0, 0), 2: (-78, 0, 0),
        4: (80, 0, 0), 5: (80, 0, 0),
        7: (-2, 0, 0), 8: (-2, 0, 0),
        16: (0, 0, -69), 17: (0, 0, 69),
        18: (0, -65, 0), 19: (0, 65, 0),
    }
    for joint_id, axis_angle in degrees.items():
        pose[joint_id] = torch.deg2rad(torch.tensor(axis_angle, dtype=torch.float32))
    pose[25:] = torch.as_tensor(model.hand_mean, dtype=torch.float32).reshape(30, 3)
    origin = torch.zeros(3)
    _, rest = model.forward(pose, origin, mesh=False)
    trustworthy = ("left_shoulder", "right_shoulder", "left_knee", "right_knee", "left_ankle", "right_ankle")
    offsets = [np.asarray(triangulated[name]["point_m"]) - rest[joint_map[name]].numpy()
               for name in trustworthy if name in triangulated and triangulated[name]["point_m"] is not None]
    if not offsets:
        raise ValueError("Could not establish initial position from the input views")
    t_chair = np.median(offsets, axis=0)
    return pose, torch.as_tensor(np.asarray(model_to_chair).T @ t_chair, dtype=torch.float32)


def optimize(model, targets, pose, transl, chair_constraints=None, mode="image_only", *, head=None, silhouette=None,
             silhouette_weight=1.0, silhouette_only=False, silhouette_trace=None, distal=None, distal_trace=None):
    import torch

    if mode not in ("image_only", "collision", "contact"):
        raise ValueError(f"Unknown fitting mode: {mode}")
    constrained = mode != "image_only"
    if silhouette_only and (silhouette is None or constrained):
        raise ValueError("A sealed silhouette start requires masks and image-only mode")
    if distal is not None and (constrained or head is not None or silhouette is not None):
        raise ValueError("Distal refinement uses a sealed G1 start and the original body observations")
    if constrained and chair_constraints is None:
        raise ValueError("Expected chair constraints")
    pose_start = pose.clone()
    transl_start = transl.clone()
    active = torch.zeros_like(pose)
    # Unobserved axial twists and hand articulation use the prior.
    active[[0, 1, 2, 3, 6, 9, 16, 17, 18, 19]] = 1.
    active[[4,5,7,8,10,11], 0] = 1.
    if head is not None:
        active[[12, 15]] = 1.
    if distal is not None:
        active[[20, 21]] = 1.
    delta = torch.zeros_like(pose, requires_grad=True)
    t = transl_start.clone().requires_grad_()

    def objective(include_pose, include_constraints, include_silhouette):
        p = pose_start + delta * active if include_pose else pose_start
        full_mesh = (include_constraints and constrained) or include_silhouette
        if full_mesh:
            v, j = model.forward(p, t)
        elif head is not None:
            v, j = model.forward(p, t, vertex_indices=head.vertex_indices)
        elif distal is not None:
            v, j = model.forward(p, t, vertex_indices=distal.vertex_indices)
        else:
            v, j = model.forward(p, t, mesh=False)
        prior = delta.square().sum() if include_pose else 0.
        loss = targets.loss(j) + 7.0 * prior + 35.0 * (t - transl_start).square().sum()
        if head is not None:
            points = v[head.vertex_indices] if full_mesh else v
            loss = loss + head.loss(points)
        if distal is not None:
            loss = loss + distal.loss(v, j)
        if include_silhouette:
            loss = loss + silhouette_weight * silhouette.loss(v)
        if include_constraints and constrained:
            terms = chair_constraints.losses(v)
            loss = loss + 2.0e6 * (terms["collision"] + terms["ground"])
            if mode == "contact":
                loss = loss + 2.0e5 * terms["contact"] + 3.0e5 * terms["floor"]
        return loss

    def step(parameters, include_pose, include_constraints, steps, include_silhouette=False):
        solver = torch.optim.LBFGS(parameters, lr=0.7, max_iter=steps,
                                  tolerance_grad=1e-6, line_search_fn="strong_wolfe")

        def closure():
            solver.zero_grad()
            loss = objective(include_pose, include_constraints, include_silhouette)
            loss.backward()
            return loss

        solver.step(closure)
        if (include_silhouette and silhouette_trace is not None) or (distal is not None and distal_trace is not None):
            state = solver.state[parameters[0]]
            return dict(iterations=int(state["n_iter"]), evaluations=int(state["func_evals"]))

    if distal is not None:
        stats = step([delta, t], True, False, 80)
        if distal_trace is not None:
            distal_trace.update(stats)
    elif not silhouette_only:
        step([t], False, False, 30)
        step([delta, t], True, False, 80)
    if constrained:
        with torch.no_grad():
            before_constraints, _ = model.forward(pose_start + delta * active, t)
            geometry = chair_constraints.losses(before_constraints)
        if mode == "contact" or (geometry["collision"] + geometry["ground"]).item() > 0:
            step([delta, t], True, True, 115)
    if silhouette is not None:
        for _ in range(4):
            with torch.no_grad():
                mesh, _ = model.forward(pose_start + delta * active, t)
            matches = silhouette.refresh(mesh.numpy())
            stats = step([delta, t], True, constrained, 25, include_silhouette=True)
            if silhouette_trace is not None:
                silhouette_trace.append(dict(matches=matches, **stats))
    fitted = pose_start + delta.detach() * active
    return fitted, t.detach()


def observed_error(cameras, points, observations):
    by_view = {}
    for cam in cameras:
        errors = []
        for name, item in observations["views"][cam.id].items():
            if name in points and item["valid"]:
                pixel, depth = cam.project(points[name])
                if depth > 0:
                    errors.append(float(np.linalg.norm(pixel - item["pixel"])))
        by_view[cam.id] = errors
    return {"all": summarize(error for errors in by_view.values() for error in errors),
            "by_view": {name: summarize(errors) for name, errors in by_view.items()}}


def reference_evaluation(case, output, fitted, initial):
    from .case import decode_camera

    references = read_json(case / "reference" / "points.json")
    raw_side = read_json(case / "reference" / "eval_camera.json")
    side = decode_camera(case, raw_side, "reference")
    world = references["joints_m"]
    names = [name for name in fitted if name in world]
    results = {}
    for label, points in (("initial", initial), ("fitted", fitted)):
        results[label] = {
            "joint_error_mm": summarize(np.linalg.norm(points[name] - world[name]) * 1000 for name in names),
            "held_out_error_px": summarize(np.linalg.norm(side.project(points[name])[0] -
                                                         references["pixels"][side.id][name]) for name in names),
        }
    results["per_joint_error_mm"] = {name: float(np.linalg.norm(fitted[name]-world[name])*1000)
                                     for name in names}
    refs = {name: references["pixels"][side.id][name] for name in names}
    estimate = {name: side.project(fitted[name])[0] for name in names}
    draw_comparison(case / raw_side["image"], output / "overlay_side.png", side.id,
                    refs, estimate, {}, True, estimate_label="Fitted SMPL-X")
    return results


def fit_case(case, observations_path, model_path, chair_path, output, mode="image_only", evaluate=False):
    import torch
    from .body import BodyModel, JOINT_INDEX, MODEL_TO_CHAIR, save_pose
    from .collision import ChairConstraints, assess_mesh

    case, output = Path(case).resolve(), Path(output)
    cameras = load_cameras(case)
    observations = read_json(Path(observations_path))
    triangulated = triangulate_observations(
        cameras, observations, observations.get("max_reprojection_error_px", 10.)
    )
    body = BodyModel(model_path)
    chair = read_json(Path(chair_path))
    pose, translation = initial_guess(body, triangulated, JOINT_INDEX, MODEL_TO_CHAIR)
    with torch.no_grad():
        _, before = body.forward(pose, translation, mesh=False)
    targets = FittingInputs.from_observations(cameras, observations, triangulated, JOINT_INDEX)
    constraints = ChairConstraints(chair, body.template)
    fit_pose, fit_translation = optimize(body, targets, pose, translation, constraints, mode)
    with torch.no_grad():
        vertices, joints = body.forward(fit_pose, fit_translation)
        residuals, depth = targets.residuals(joints)
        if not torch.isfinite(vertices).all() or (depth <= 0).any():
            raise ValueError("Fitting produced an invalid mesh or joints behind a camera")
    output.mkdir(parents=True, exist_ok=True)
    initial = {name: before[JOINT_INDEX[name]].numpy() for name in triangulated}
    fitted = {name: joints[JOINT_INDEX[name]].numpy() for name in triangulated}

    save_pose(output / "fit.npz", fit_pose.numpy(), fit_translation.numpy())
    np.savez_compressed(output / "mesh.npz", vertices=vertices.numpy(), faces=body.faces)
    write_json(output / "joints.json", {name: value.tolist() for name, value in fitted.items()})
    result = {
        "mode": mode,
        "observation_source": "MediaPipe",
        "fit_observation_count": len(residuals),
        "hip_weight_multiplier": 0.12,
        "input_camera_ids": [c.id for c in cameras],
        "image_error_px": {"initial": observed_error(cameras, initial, observations),
                           "fitted": observed_error(cameras, fitted, observations)},
        "geometry": assess_mesh(vertices.numpy(), body.faces, chair, body.template),
    }
    for cam in cameras:
        valid = {name: item["pixel"] for name, item in observations["views"][cam.id].items()
                 if name in fitted and item["valid"]}
        estimate = {name: cam.project(fitted[name])[0] for name in valid}
        draw_comparison(case / "images" / f"{cam.id}.png", output / f"overlay_{cam.id}.png",
                        cam.id, valid, estimate, {}, False, estimate_label="Fitted SMPL-X",
                        reference_label="MediaPipe detection")
    if evaluate:
        result["synthetic_reference"] = reference_evaluation(case, output, fitted, initial)
    write_json(output / "metrics.json", result)
    return result
