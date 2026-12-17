"""Finite objectives use R1-B faces and all assigned skin vertices.

Only the repulsion proxy continues to use a fixed sparse draw. Distances in
this file are in mm after projection. The final test always uses verify().
"""
import numpy as np
import torch

from . import thresholds as th
from .regions import body_regions
from .signature import interaction_surfaces


def _points(v, parts, name):
    if name not in parts or len(parts[name]) == 0:
        raise ValueError(f"Missing skin samples for {name}")
    return v[parts[name]]


def coordinates(points, face):
    """Outward gap, tangential overshoot, closed footprint membership."""
    if not len(points) or not face.bounds:
        raise ValueError(f"Missing points or bounds for {face.name}")
    gap = (points[:, face.axis] - face.offset) * face.normal_sign * 1000
    overflow = []
    for key, (lo, hi) in face.bounds.items():
        p = points[:, "xyz".index(key)]
        overflow.append(((lo - p).relu() + (p - hi).relu()) * 1000)
    tangent = torch.linalg.vector_norm(torch.stack(overflow, 1), dim=1)
    return gap, tangent


def _reach(points, face, high):
    gap, tangent = coordinates(points, face)
    normal = (th.CONTACT_GAP_LOW_MM - gap).relu() + (gap - high).relu()
    # Min over points, not over parts. Even a wholly missed rectangle
    # contributes a gradient through its closest edge.
    return (normal.square() + tangent.square()).min() / high ** 2


def _unload(points, seat):
    gap, tangent = coordinates(points, seat)
    inside = (tangent == 0) & (gap >= th.CONTACT_GAP_LOW_MM) & (gap <= th.CONTACT_GAP_HIGH_MM)
    # Exit through the exterior. Include the exact 5 mm boundary in the
    # forbidden set. The existing aim margin is for optimization only.
    push = th.CONTACT_GAP_HIGH_MM + th.SUPPORT_AIM_LOW_MM - gap
    return (torch.where(inside, push, 0.).max() / th.CONTACT_GAP_HIGH_MM).square()


def _side(points, surfaces):
    sides = [coordinates(points, surfaces[name])
             for name in ("lateral_outside", "lateral_outside_mirror")]
    gap, tangent = (torch.cat(pair) for pair in zip(*sides))
    outside = (gap >= 0) & (tangent == 0)
    nearest = torch.where(outside, gap, torch.inf).amin()
    lo, hi = th.PROXIMITY_MIN_MM, th.PROXIMITY_MAX_MM
    width = hi - lo

    def penalty(x):
        low = torch.where(x <= lo, lo + th.SUPPORT_AIM_LOW_MM - x, 0.)
        return (low.square() + (x - hi).relu().square()) / width ** 2

    if outside.any():
        return penalty(nearest)
    return (penalty(gap) + (tangent / width).square()).amin()


def finite_interaction(spec, vertices, furniture, parts):
    name = spec["id"]
    th.spec_by_id(name)
    faces = {r.name: r for r in interaction_surfaces(furniture)}
    # Compare in double like measure_surfaces, especially on offset faces.
    v = vertices.double()
    if name == "stand_beside":
        ids = [torch.as_tensor(ids, dtype=torch.long) for ids in parts.values() if len(ids)]
        if not ids:
            raise ValueError("Missing side skin samples")
        return _solid(v, furniture) + _side(v[torch.cat(ids)], faces)

    legs = [_points(v, parts, key) for key in th.LOAD_REGIONS["seat"]]
    seat = faces["seat_top"]
    high = th.CONTACT_GAP_HIGH_MM
    if name == "touch_back":
        hand = torch.stack([_reach(_points(v, parts, part), faces[face], min(high, th.INCIDENTAL_MAX_MM))
                            for part in spec["required"] for face in ("backrest_front", "backrest_top")])
        return hand.amin() + sum(_unload(leg, seat) for leg in legs)
    support = sum(_reach(leg, seat, high) for leg in legs) / len(legs)
    if name == "lean_back":
        support = support + _reach(_points(v, parts, "torso"), faces["backrest_front"],
                                   min(high, th.BACK_LOAD_MAX_MM))
    return support


@torch.no_grad()
def geometry_seed(spec_id, body, furniture, limits):
    """Category priors only. Position the forward skin in furniture XYZ metres."""
    th.spec_by_id(spec_id)
    sitting = spec_id in ("sit_seat", "lean_back")
    degrees = np.zeros((55, 3))
    if sitting:
        degrees[1:3, 0], degrees[4:6, 0] = -90., 90.
    # Lower arms from T-pose, leaving room at the flanks.
    degrees[16:18, 2] = (-60., 60.)
    for i, row in enumerate(limits.rows):
        for j, axis in enumerate("xyz"):
            lo, hi = row[axis]
            pad = th.JOINT_LIMIT_MARGIN_DEG if lo != hi else 0.
            degrees[i, j] = np.clip(degrees[i, j], lo + pad, hi - pad)
    q = np.deg2rad(degrees).astype(np.float32)
    skin, joints = body(torch.from_numpy(q), torch.zeros(3), mesh=True)
    v, j = skin.numpy(), joints.numpy()
    parts = body_regions(body)
    seat, front = furniture.by_name("seat_top"), furniture.by_name("backrest_front")
    target = th.SUPPORT_TARGET_MM / 1000
    shift = np.zeros(3)
    shift[2] = furniture.floor_z - v[:, 2].min()
    if sitting:
        shift[0] = np.mean(seat.bounds["x"]) - j[0, 0]
        # Put the knees beyond the front edge by the calf radius, leaving
        # room for the back of the torso. Lean aligns it to the back plane.
        calf = np.concatenate([v[parts[key]] for key in ("left_calf", "right_calf")])
        back = front.offset + target - v[parts["torso"], 1].min()
        shift[1] = back if spec_id == "lean_back" else max(back, seat.bounds["y"][1] - calf[:, 1].min())
        thighs = v[np.concatenate([parts[k] for k in th.LOAD_REGIONS["seat"]])]
        inside = np.ones(len(thighs), dtype=bool)
        for i, key in enumerate("xy"):
            lo, hi = seat.bounds[key]
            inside &= (thighs[:, i] + shift[i] >= lo) & (thighs[:, i] + shift[i] <= hi)
        if not inside.any():
            raise ValueError("No initial thigh projection inside seat")
        shift[2] = seat.offset + target - thighs[inside, 2].min()
    elif spec_id == "touch_back":
        # Approach the end of the backrest from outside the seat.
        hand = v[parts["left_hand"]]
        shift[0] = front.bounds["x"][1] - hand[:, 0].min()
        shift[1] = front.offset + target - hand[:, 1].min()
    else:
        side = furniture.by_name("lateral_outside")
        sign = side.normal_sign
        gap = (th.PROXIMITY_MIN_MM + th.PROXIMITY_MAX_MM) / 2000
        shift[0] = side.offset + sign * (gap - (sign * v[:, 0]).min())
        shift[1] = np.mean(side.bounds["y"]) - j[0, 1]
    return q, (shift @ body.model_to_chair.numpy()).astype(np.float32)

def _solid(vertices, furniture):
    gaps = []
    for box in furniture.cad["collision_boxes"]:
        low, high = (vertices.new_tensor(box[key]) for key in ("min", "max"))
        delta = (vertices - (low + high) / 2).abs() - (high - low) / 2
        signed = torch.linalg.vector_norm(delta.relu(), dim=-1) + delta.amax(dim=-1).clamp(max=0)
        gaps.append(signed.amin())
    gap = torch.stack(gaps).amin() * 1000
    lo, hi = th.PROXIMITY_MIN_MM, th.PROXIMITY_MAX_MM
    return ((torch.where(gap <= lo, lo + th.SUPPORT_AIM_LOW_MM - gap, 0.)
             + (gap - hi).relu()) / (hi - lo)).square()
