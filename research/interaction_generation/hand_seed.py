"""Analytic, sparse hand placement for candidate poses and finite CAD regions."""

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation
import torch

from .geometry import SurfaceQuery


_SIDES = ("left", "right")
_ARMS = ((16, 18, 20), (17, 19, 21))
# Anatomical heel, radial and ulnar surface landmarks in the SMPL-X topology.
_PALM_LANDMARKS = (
    (4869, 4734, 4868, 4629, 4689, 4661, 4620, 4664, 4666, 5394, 5391, 4692),
    (7605, 7470, 7604, 7588, 7425, 7397, 7356, 7400, 7402, 8128, 8125, 7403),
)
_PALM_CLEARANCE_M = 0.0009


def _direction(vector, fallback):
    vector = np.asarray(vector, dtype=float)
    length = np.linalg.norm(vector)
    return vector / length if length > 1e-10 else np.asarray(fallback, dtype=float)


def _perpendicular(axis):
    unit_axis = np.eye(3)[np.argmin(np.abs(axis))]
    return _direction(unit_axis - (unit_axis @ axis) * axis, unit_axis)


def _tangent(vector, normal):
    return vector - (vector @ normal) * normal


def _between(source, target):
    source = _direction(source, [0., 1., 0.])
    target = _direction(target, source)
    axis = np.cross(source, target)
    sine = np.linalg.norm(axis)
    cosine = source @ target
    if sine < 1e-10:
        return np.eye(3) if cosine >= 0. else Rotation.from_rotvec(np.pi * _perpendicular(source)).as_matrix()
    return Rotation.from_rotvec(axis * (np.arctan2(sine, cosine) / sine)).as_matrix()


def solve_two_bone(shoulder, target, upper_length, lower_length, pole):
    """Return the elbow and reachable wrist. Pole is a direction from the shoulder."""
    shoulder = np.asarray(shoulder, dtype=float)
    delta = np.asarray(target, dtype=float) - shoulder
    a, b = float(upper_length), float(lower_length)
    if min(a, b) <= 0 or not np.isfinite([a, b]).all():
        raise ValueError("Two-bone IK requires positive finite bone lengths.")
    ray = _direction(delta, [0., 1., 0.])
    margin = min(1e-7, .01 * min(a, b))
    d = np.clip(np.linalg.norm(delta), abs(a - b) + margin, a + b - margin)
    direction = _direction(_tangent(np.asarray(pole, dtype=float), ray), _perpendicular(ray))
    along = (a * a - b * b + d * d) / (2. * d)
    rise = np.sqrt(max(a * a - along * along, 0.))
    return shoulder + ray * along + direction * rise, shoulder + ray * d


def _world_rotations(body, q):
    local = Rotation.from_rotvec(q.astype(float)).as_matrix()
    world = np.empty_like(local)
    world[0] = body.model_to_chair.detach().numpy() @ local[0]
    for child, parent in enumerate(body.parents, 1):
        world[child] = world[parent] @ local[child]
    return world


@dataclass(frozen=True)
class _Hand:
    basis: np.ndarray
    centroid_from_wrist: np.ndarray
    finger_rotvecs: np.ndarray
    indices: np.ndarray
    pads: np.ndarray
    clearance: np.ndarray


def _hand_template(body, rest, side, samples):
    start = 25 + 15 * side
    wrist = _ARMS[side][2]
    vertices = body.template.detach().numpy().astype(float)
    weights = body.weights.detach().numpy()
    points = vertices[list(_PALM_LANDMARKS[side])]
    origin = rest[wrist]
    centroid = points.mean(axis=0)
    normal = np.linalg.svd(points - centroid, full_matrices=False)[2][-1]
    if normal @ (centroid - origin) < 0.:
        normal = -normal
    direction = rest[np.arange(start, start + 12, 3)].mean(axis=0) - origin
    forward = _direction(_tangent(direction, normal), _perpendicular(normal))
    basis = np.column_stack((forward, np.cross(normal, forward), normal))

    finger_weights = weights[:, start:start + 15].sum(axis=1)
    mask = weights[:, wrist] + finger_weights > .5
    faces = body.faces[mask[body.faces].any(axis=1)]
    guard_ids = np.unique(faces)
    elbow = _ARMS[side][1]
    bone = origin - rest[elbow]
    span = (vertices - rest[elbow]) @ bone / (bone @ bone)
    forearm = np.flatnonzero((weights[:, [elbow, wrist]].sum(axis=1) > .50)
                            & (.07 <= span) & (span < .95))
    if len(forearm) > 128:
        forearm = forearm[np.linspace(0, len(forearm) - 1, 128).astype(int)]
    if samples is None:
        patches = faces[mask[faces].all(axis=1)]
        tri = vertices[patches]
        offsets = tri.mean(axis=1) - origin
        normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        along = offsets @ forward
        ventral = (normals @ normal) >= .4 * np.linalg.norm(normals, axis=1)
        ids = np.unique(patches[(.013 <= along) & (along <= .093) & (offsets @ normal >= .003) & ventral])
        samples = ids[weights[ids, wrist] > finger_weights[ids]]
        if not len(samples):
            samples = _PALM_LANDMARKS[side]
    samples = np.asarray(samples)
    if (samples.ndim != 1 or not len(samples) or samples.dtype.kind not in "iu"
            or samples.min() < 0 or samples.max() >= len(vertices)):
        raise ValueError("Palm samples must index nonempty SMPL-X surface points.")
    samples = np.unique(samples.astype(np.int64))
    indices = np.unique(np.concatenate((guard_ids, forearm, samples)))

    # Project digit bones into the palm tangent with shared long-finger and thumb extension.
    finger_pose = np.empty((15, 3), dtype=np.float32)
    for first in range(start, start + 15, 3):
        last = first + 2
        tail = _direction(rest[last] - rest[last - 1], forward)
        cap = vertices[weights[:, last] >= .45]
        advance = (cap - rest[last]) @ tail
        tip = cap[advance >= advance.max() - .004].mean(axis=0)
        bones = np.diff(np.vstack((rest[first:first + 3], tip)), axis=0)
        parent = np.eye(3)
        extension = 24. if first == start + 12 else 15.
        for segment, bone in enumerate(bones):
            ray = _direction(parent @ bone, forward)
            tangent = _direction(_tangent(ray, normal), forward)
            axis = np.cross(tangent, normal)
            angle = -np.arctan2(ray @ normal, ray @ tangent)
            angle -= np.deg2rad(extension * (1., .5, 0.)[segment])
            rotvec = (parent.T @ axis) * angle
            finger_pose[first - start + segment] = rotvec
            parent = parent @ Rotation.from_rotvec(rotvec).as_matrix()
    return _Hand(basis, vertices[samples].mean(axis=0) - origin, finger_pose,
                 indices, np.searchsorted(indices, samples), np.searchsorted(indices, guard_ids))


def _apply_arm(q, arm, parent_rotation, rest, shoulder, target, pole, wrist_rotation):
    shoulder_id, elbow_id, wrist_id = arm
    upper = rest[elbow_id] - rest[shoulder_id]
    lower = rest[wrist_id] - rest[elbow_id]
    elbow, wrist = solve_two_bone(shoulder, target, np.linalg.norm(upper), np.linalg.norm(lower), pole)
    upper_goal, lower_goal = elbow - shoulder, wrist - elbow
    shoulder_world = _between(parent_rotation @ upper, upper_goal) @ parent_rotation
    elbow_world = _between(parent_rotation @ lower, lower_goal) @ parent_rotation
    forearm_aligned = wrist_rotation @ _between(lower, wrist_rotation.T @ lower_goal)
    twist = Rotation.from_matrix(forearm_aligned @ elbow_world.T).as_rotvec()
    elbow_world = Rotation.from_rotvec(.75 * twist).as_matrix() @ elbow_world
    q[list(arm)] = Rotation.from_matrix(np.stack((
        parent_rotation.T @ shoulder_world,
        shoulder_world.T @ elbow_world,
        elbow_world.T @ wrist_rotation,
    ))).as_rotvec()


def _contact_rows(contacts):
    for side, name in enumerate(_SIDES):
        positive = [c for c in contacts if c["body_part"] == f"{name}_palm"
                    and c["role"] in {"touch", "support"} and c.get("strength") != "forbidden"]
        if positive:
            yield side, max(positive, key=lambda c: c.get("strength") == "required")


def _observed_forearm(observations, name):
    """Use only observations which come with explicit furniture-frame axes."""
    if isinstance(observations, Mapping):
        views = observations.get("view_axes", {})
        rows = observations.get("pose_observations", ())
    else:
        views, rows = {}, observations or ()
    for row in rows:
        if row.get("segment") != f"{name}_forearm" or row.get("visibility") == "occluded":
            continue
        if isinstance(views, Mapping):
            defaults = views.get(row.get("view_id"))
        else:
            defaults = views
        axes = row.get("view_axes", defaults)
        if axes is None or "direction_xy" not in row:
            continue
        axes, direction = np.asarray(axes, dtype=float), np.asarray(row["direction_xy"], dtype=float)
        if axes.shape == (2, 3) and direction.shape == (2,) and np.isfinite(axes).all() and np.isfinite(direction).all():
            return _direction(direction @ axes, [0., 0., 0.]) * float(row.get("confidence", 1.))
    return np.zeros(3)


def _nearest_surface(cad, region, points):
    if region != "ground":
        return cad.nearest(points, region)
    projected = points.copy()
    projected[:, 2] = 0.
    return SurfaceQuery(np.abs(points[:, 2]), np.full(len(points), -1), projected,
                        np.broadcast_to([0., 0., 1.], points.shape))


def _landing(cad, region, edge, shoulder, forward, outward, width, side, variant, observation):
    query = _nearest_surface(cad, region, shoulder[None])
    near, normal = query.closest_m[0], query.normal[0]
    fingers = _direction(_tangent(forward, normal), _perpendicular(normal))
    outward = _direction(_tangent(outward, normal), np.cross(fingers, normal))
    # A geometric near-edge datum keeps the wrist reachable even on deep surfaces.
    stagger = (.018 + .009 * (variant % 3)) * (-1. if side == 0 else 1.)
    guess = near + fingers * (.083 + stagger) + outward * np.clip(.54 * width, .10, .23)
    guess += .040 * _tangent(observation, normal)
    hit = _nearest_surface(cad, region, np.asarray(edge.get("target_xyz_m", guess), dtype=float)[None])
    return hit.closest_m[0], hit.normal[0]


def _gaps(cad, region, vertices):
    hit = _nearest_surface(cad, region, vertices)
    signed = np.einsum("ij,ij->i", vertices - hit.closest_m, hit.normal)
    footprint = hit.distance_m**2 - signed**2 <= .0015**2
    return hit.distance_m, signed, footprint


def _relieve_fold(cad, region, center, direction, normal, wrist_from_shoulder, minimum_reach):
    # Move along the original support patch until the elbow has room to hinge.
    squared_deficit = minimum_reach**2 - wrist_from_shoulder @ wrist_from_shoulder
    if squared_deficit <= 0.:
        return center
    along = wrist_from_shoulder @ direction
    travel = np.clip(np.sqrt(along**2 + squared_deficit) - along, 0., .17)
    hit = _nearest_surface(cad, region, (center + travel * direction)[None])
    return hit.closest_m[0] if hit.normal[0] @ normal > .95 else center


def _fit_hand(body, cad, region, contact, hand, side, seed, t, rest, shoulder, parent_rotation,
              center, normal, forward, outward, observation, bilateral):
    forward = _direction(_tangent(forward, normal), _perpendicular(normal))
    lateral = np.cross(-normal, forward)
    palm_basis = np.column_stack((forward, lateral, -normal))
    arm = _ARMS[side]
    finger_start = 25 + 15 * side
    sparse_indices = torch.from_numpy(hand.indices)
    reach = np.linalg.norm(np.diff(rest[list(arm)], axis=0), axis=1).sum()
    reach_fraction = (.69 if side == 0 else .78) if bilateral else .71
    outward = _direction(_tangent(outward, normal), lateral)
    reach_direction = _direction(.84 * forward + .42 * outward, forward)
    gap_window = float(contact.get("max_gap_m", .010))
    pads = hand.pads
    required = 1 if contact["role"] == "touch" else max(min(3, len(pads)), int(np.ceil(.15 * len(pads))))
    best_score, best_q = None, seed
    options = ((-3., 11., -.15, True), (-3., 11., .30, True),
               (-3., 11., .65, True), (3., 7., .30, True),
               (-9., 15., .30, True), (-3., 11., -.15, False))
    for pitch, roll, pole_elevation, extend in options:
        pole = outward - .36 * forward + pole_elevation * normal - .48 * observation
        tilt = Rotation.from_rotvec(np.deg2rad(pitch) * lateral).as_matrix()
        bank = Rotation.from_rotvec(np.deg2rad(roll) * (-1. if side == 0 else 1.) * forward).as_matrix()
        rotation = bank @ tilt @ palm_basis @ hand.basis.T
        offset = rotation @ hand.centroid_from_wrist - _PALM_CLEARANCE_M * normal
        landing = center
        if extend and "target_xyz_m" not in contact:
            landing = _relieve_fold(cad, region, center, reach_direction, normal,
                                    center - offset - shoulder, reach * reach_fraction)
        target = landing - offset
        trial = seed.copy()
        trial[finger_start:finger_start + 15] = hand.finger_rotvecs
        for step in range(3):
            _apply_arm(trial, arm, parent_rotation, rest, shoulder, target, pole, rotation)
            with torch.inference_mode():
                vertices, joints = body(torch.from_numpy(trial), t, vertex_indices=sparse_indices)
            points = vertices.numpy().astype(float)
            distance, signed, footprint = _gaps(cad, region, points)
            exposed = hand.clearance[footprint[hand.clearance]]
            if step == 2 or not len(exposed):
                break
            correction = _PALM_CLEARANCE_M - signed[exposed].min()
            if abs(correction) < .00015:
                break
            target += np.clip(correction, -.025, .045) * normal

        below = max(0., -float(signed[exposed].min())) if len(exposed) else 0.
        inside_proxy = 0.
        if cad.closed:
            hit = cad.nearest(points)
            inside_proxy = max(0., -float(np.einsum("ij,ij->i", points - hit.closest_m, hit.normal).min()))
        penetration = max(below, inside_proxy)
        close_count = int(((distance[pads] <= gap_window) & (signed[pads] >= -1e-5)).sum())
        wrist_reach = np.linalg.norm(joints[arm[2]].numpy() - shoulder)
        fold = max(0., .66 - wrist_reach / reach)
        score = (penetration > 1e-5, penetration, max(required - close_count, 0),
                 fold, -close_count, float(np.median(distance[pads])))
        if best_score is None or score < best_score:
            best_score, best_q = score, trial
    return best_q


def dress_hands(body, cad, contacts, observations, q, t, variant=0):
    """Return float32 pose with analytic palm seeds, leaving native translation untouched.

    Contacts use `body_part`, `role`, and `surface` (or schema `region_id`). `samples`
    and a finite bound `target_xyz_m` are optional. Image directions are used only
    when an explicit two-row furniture-frame `view_axes` mapping accompanies them.
    Free hands and all non-arm pose rows are preserved. The final candidate still
    requires the independent full CAD and body acceptance.
    """
    result = np.array(q, dtype=np.float32, copy=True)
    active = list(_contact_rows(tuple(contacts)))
    if not active:
        return result
    rest = body.rest_joints.detach().numpy().astype(float)
    native_t = torch.as_tensor(t, dtype=torch.float32)
    with torch.inference_mode():
        _, joints = body(torch.from_numpy(result), native_t, mesh=False)
    joints = joints.numpy().astype(float)
    frames = _world_rotations(body, result)
    forward, right = frames[9, :, 2], -frames[9, :, 0]
    width = np.linalg.norm(joints[17] - joints[16])
    for side, contact in active:
        region = contact.get("surface", contact.get("region_id"))
        if region != "ground" and region not in cad.regions:
            continue
        shoulder_id = _ARMS[side][0]
        shoulder = joints[shoulder_id]
        parent_rotation = frames[body.parents[shoulder_id - 1]]
        outward = right * (-1. if side == 0 else 1.)
        observed = _observed_forearm(observations, _SIDES[side])
        center, normal = _landing(cad, region, contact, shoulder, forward, outward, width,
                                  side, int(variant), observed)
        hand = _hand_template(body, rest, side, contact.get("samples"))
        result = _fit_hand(body, cad, region, contact, hand, side, result, native_t, rest,
                           shoulder, parent_rotation, center, normal, forward, outward, observed,
                           len(active) == 2)
    return result
