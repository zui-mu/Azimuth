"""Bounded, one-segment completions for occluded forearms and shins."""

from numbers import Integral
from typing import NamedTuple

import numpy as np
from scipy.spatial.transform import Rotation
import torch

from azimuth.body import JOINT_COUNT, JOINT_INDEX


# Keep local edits modest even when the coarse rotation is off the anatomical hinge.
_MAX_EDIT_RAD = np.deg2rad(45.)
_MIN_SEPARATION_RAD = np.deg2rad(1.)
_FORWARD = np.array([0., 1., 0.])
_DOWN = np.array([0., 0., -1.])
_LIMBS = {
    f"{side}_{limb}": (JOINT_INDEX[f"{side}_{joint}"], JOINT_INDEX[f"{side}_{tip}"])
    for side in ("left", "right")
    for limb, joint, tip in (("forearm", "elbow", "wrist"), ("shin", "knee", "ankle"))
}


class LimbCompletion(NamedTuple):
    status: str
    q: np.ndarray | None
    receipts: tuple[dict, ...]


def _native_array(value, shape, name):
    array = np.asarray(value)
    if (array.shape != shape or array.dtype.kind not in "fiu"
            or not np.isfinite(array).all() or np.any(np.abs(array.astype(float)) > np.finfo(np.float32).max)):
        raise ValueError(f"Expected finite {name} with shape {shape} in SMPL-X native axes.")
    return array


def _limb_joints(limb):
    try:
        return _LIMBS[limb]
    except KeyError as exc:
        raise ValueError(f"Unsupported occluded limb {limb!r}.") from exc


def _parent_frame(body, rotations, joint):
    """Compose the ancestor rotations, mapping native local axes to furniture axes."""
    chain = []
    while joint != 0:
        joint = body.parents[joint - 1]
        chain.append(joint)
    frame = body.model_to_chair.detach().cpu().numpy()
    for ancestor in reversed(chain):
        frame = frame @ rotations[ancestor].as_matrix()
    return frame


def _nearest_bend(angle, lower, upper):
    angle %= 2 * np.pi
    if lower <= angle <= upper:
        return angle
    return max((lower, upper), key=lambda bound: np.cos(angle - bound))


def _bounded_bends(current, hinge, max_bend):
    """Intersect anatomical flexion with a geodesic ball around the input rotation."""
    quat = current.as_quat(canonical=True)
    axial = quat[:3] @ hinge
    # The absolute quaternion dot product against a hinge rotation at angle b
    # is scale * abs(cos((b - center) / 2)). Its arccos gives half the edit angle.
    scale = np.hypot(axial, quat[3])
    cutoff = np.cos(_MAX_EDIT_RAD / 2.)
    if scale < cutoff:
        return None
    center = 2. * np.arctan2(axial, quat[3])
    preferred = _nearest_bend(center, 0., max_bend)
    center += 2. * np.pi * round((preferred - center) / (2. * np.pi))
    radius = 2. * np.arccos(min(1., cutoff / scale))
    lo, hi = max(0., center - radius), min(max_bend, center + radius)
    return (lo, hi, preferred) if lo <= hi else None


def _proposals(body, q, t, joint, tip, is_shin):
    rest = body.rest_joints
    bone = (rest[tip] - rest[joint]).detach().cpu().numpy().astype(float)
    length = float(np.linalg.norm(bone))
    if not np.isfinite(length) or length <= 1e-8:
        return []
    bone /= length
    # Knees flex about native +X. Each elbow bends its shaped distal bone
    # toward native +Z (anterior), yielding mirrored hinges on the two sides.
    hinge = np.array([1., 0., 0.]) if is_shin else np.cross(bone, [0., 0., 1.])
    hinge_length = np.linalg.norm(hinge)
    if hinge_length <= 1e-8:
        return []
    hinge /= hinge_length
    radial = bone - (bone @ hinge) * hinge
    tangent = np.cross(hinge, radial)
    if np.linalg.norm(tangent) <= 1e-8:
        return []

    rotations = Rotation.from_rotvec(q)
    bounds = _bounded_bends(rotations[joint], hinge, np.deg2rad(150. if is_shin else 145.))
    if bounds is None:
        return []
    lo, hi, preferred = bounds
    parent = _parent_frame(body, rotations, joint)
    with torch.inference_mode():
        _, joints = body(torch.as_tensor(q, dtype=rest.dtype, device=rest.device),
                         torch.as_tensor(t, dtype=rest.dtype, device=rest.device), mesh=False)
    direction = (joints[tip] - joints[joint]).detach().cpu().numpy() / length

    bends = []
    for name, goal in (("direction", direction), ("forward", _FORWARD), ("down", _DOWN)):
        local = parent.T @ goal
        along, across = local @ radial, local @ tangent
        angle = preferred if np.hypot(along, across) <= 1e-6 else np.arctan2(across, along)
        bend = _nearest_bend(angle, lo, hi)
        if abs(bend - preferred) <= 1e-6:
            bend = preferred
        if all(abs(bend - existing) >= _MIN_SEPARATION_RAD for _, existing in bends):
            bends.append((name, bend))
    if len(bends) == 1:
        # Coincident directions still get a second, modest flexion trial when the bound allows it.
        first = bends[0][1]
        room = max((lo, hi), key=lambda bound: abs(bound - first)) - first
        if abs(room) > 1e-6:
            bends.append(("flexion", first + np.clip(room, -np.deg2rad(15.), np.deg2rad(15.))))
    return [(name, hinge * bend, float(bend), length) for name, bend in bends]


def complete_limb(body, cad, q, t, limb, *, core=False, verifier=None, contacts=()):
    """Return ``(status, q, receipts)`` for one elbow or knee completion.

    ``q`` and ``t`` are native SMPL-X axis angles and root translation. Only the
    occluded segment's hinge rotation can change. For an invisible core limb,
    ``core=True`` returns ``need_more_views`` before reading the pose or geometry.
    A supplied verifier must expose
    ``StaticVerifier.evaluate(q, t, cad, contacts)`` for the same body and return
    a full certificate. CAD, self-intersection and naturalness gate completion.
    Contact and support evidence is retained for downstream full-pose acceptance.
    """
    joint, tip = _limb_joints(limb)
    if core:
        return LimbCompletion("need_more_views", None, (dict(joint=joint, selected=False,
                                   reason="invisible_core_limb"),))
    q = _native_array(q, (JOINT_COUNT, 3), "pose")
    t = _native_array(t, (3,), "translation").copy()
    q = q.astype(np.result_type(q.dtype, np.float32))
    proposals = _proposals(body, q, t, joint, tip, limb.endswith("_shin"))
    if not proposals:
        return LimbCompletion("unresolved", None, (dict(joint=joint, selected=False,
                              reason="no_bounded_anatomical_candidate"),))
    if verifier is None:
        from .acceptance import StaticVerifier

        verifier = StaticVerifier(body)
    contacts = tuple(contacts)
    original = Rotation.from_rotvec(q[joint])
    receipts = []
    best_q, best_index, best_rank = None, None, (np.inf, np.inf)
    for name, rotation, bend, length in proposals:
        candidate = q.copy()
        candidate[joint] = rotation
        delta = float((original.inv() * Rotation.from_rotvec(candidate[joint])).magnitude())
        report = verifier.evaluate(candidate, t, cad, contacts)
        checks = dict(cad=report["cad"]["status"], self_intersection=report["self_intersection"]["status"],
                      **{key: report["checks"][key] for key in ("naturalness", "contacts", "support")})
        receipts.append(dict(proposal=name, joint=joint, joint_rotation_delta_rad=delta, bend_rad=bend,
                             segment_length_m=length, checks=checks, selected=False))
        # The geodesic edit is the primary smoothness cost. Less bend breaks a tie.
        rank = (delta, bend)
        if rank < best_rank and all(checks[key] == "pass" for key in ("cad", "self_intersection", "naturalness")):
            best_q, best_index, best_rank = candidate, len(receipts) - 1, rank
    if best_index is None:
        return LimbCompletion("unresolved", None, tuple(receipts))
    receipts[best_index]["selected"] = True
    return LimbCompletion("completed", best_q, tuple(receipts))


def route_conflicts(base_q, alternatives, *, limit=3):
    """Return up to ``limit`` distinct one-limb poses in input priority order.

    ``alternatives`` yields ``(limb, alternative_q)`` pairs. From each native
    55-joint alternate pose, copy only that limb's hinge into a fresh base pose.
    """
    if not isinstance(limit, Integral) or isinstance(limit, bool) or limit < 0:
        raise ValueError("limit must be a nonnegative integer.")
    base = _native_array(base_q, (JOINT_COUNT, 3), "base pose")
    if limit == 0:
        return ()
    poses, seen = [], set()
    for limb, alternative_q in alternatives:
        joint, _ = _limb_joints(limb)
        alternate = _native_array(alternative_q, base.shape, "alternative pose")
        edit = (joint, *alternate[joint])
        if edit in seen or np.array_equal(alternate[joint], base[joint]):
            continue
        pose = base.astype(np.result_type(base.dtype, alternate.dtype), copy=True)
        pose[joint] = alternate[joint]
        poses.append(pose)
        seen.add(edit)
        if len(poses) == limit:
            break
    return tuple(poses)
