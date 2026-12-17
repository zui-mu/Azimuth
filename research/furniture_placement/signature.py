"""Compute the interaction signature S = (M, C, A, P) from a forward-run mesh.

The signature is what "a different kind of interaction" means. It is computed
in the furniture frame, so a rigid motion of (body, furniture) together does
not change it. Mirror images are merged because "sit the same way on the left"
and "on the right" are one kind, while a forward sit and a reverse straddle
stay apart. That is only self-consistent if front/back and left/right live in
the contact set rather than in a yaw angle.
"""

from dataclasses import replace

import numpy as np

from azimuth.collision import surface_clearance
from azimuth.geometry import box_signed_distance

from .regions import body_regions
from . import thresholds as th

MODALITIES = ("load", "incidental", "proximity")
ORIENTATIONS = ("above", "beside", "below")
POSTURES = ("upright", "squat", "reclined", "inverted", "kneeling")

CONTACT_VERSION = "placement-contact/2"
# Centroid offset from the support plane that separates above from below.
ABOVE_BELOW_MM = 100.0
CONTACT_ROLES = ("support", "back")

MIRROR_REGION = {
    "torso": "torso", "head": "head",
    "left_upper_arm": "right_upper_arm", "right_upper_arm": "left_upper_arm",
    "left_forearm": "right_forearm", "right_forearm": "left_forearm",
    "left_hand": "right_hand", "right_hand": "left_hand",
    "left_thigh": "right_thigh", "right_thigh": "left_thigh",
    "left_calf": "right_calf", "right_calf": "left_calf",
    "left_foot": "right_foot", "right_foot": "left_foot",
}


def in_contact(gap_mm):
    return gap_mm is not None and th.CONTACT_GAP_LOW_MM <= gap_mm <= th.CONTACT_GAP_HIGH_MM


def measure_surface(vertices, ids, surface, part, furniture):
    """Select the minimum admissible normal gap. Keep a witness even for misses."""
    points = vertices[ids]
    samples = surface_clearance(points, surface.surface())
    normal = points[:, surface.axis]
    gap_m = (normal - surface.offset) * surface.normal_sign
    # Recognize points exactly on translated boundaries before subtraction
    # loses precision. No epsilon is added to either acceptance interval.
    side = surface.role == "side"
    limits = ((th.PROXIMITY_MIN_MM, th.PROXIMITY_MAX_MM) if side else
              (th.CONTACT_GAP_LOW_MM, th.CONTACT_GAP_HIGH_MM))
    for limit in limits:
        boundary = surface.offset + surface.normal_sign * (limit / 1000)
        gap_m[normal == boundary] = limit / 1000
    inside = samples["inside"]
    allowed = gap_m >= (0 if side else th.CONTACT_GAP_LOW_MM / 1000)
    valid = inside & allowed
    eligible = np.flatnonzero(valid)
    row = {
        "part": part, "component": surface.component, "surface_id": surface.name,
        "role": surface.role, "normal_sign": surface.normal_sign,
        "sample_count": len(ids), "inside_count": int(inside.sum()),
        "valid_ids": ids[eligible].tolist(), "gap_mm": None,
        "contact": False, "proximity": False, "reason": "no_samples",
        "vertex_id": None, "skin_m": None, "landing_m": None,
        "normal_gap_mm": None, "inside": False, "allowed_side": False,
        "in_window": False, "rectangle_mm": None, "box_signed_mm": None,
        "projection_m": None, "witness_rectangle_mm": None,
    }
    if not len(ids):
        return row
    landing = points.copy()
    landing[:, surface.axis] = surface.offset
    for axis, interval in (surface.bounds or {}).items():
        index = "xyz".index(axis)
        landing[:, index] = np.clip(points[:, index], *interval)
    distance = np.linalg.norm(points - landing, axis=1)
    row["rectangle_mm"] = float(distance.min() * 1000)
    if len(eligible):
        index = eligible[np.argmin(gap_m[eligible])]
        gap = float(gap_m[index] * 1000)
        row["gap_mm"] = gap
        row["contact"] = surface.role in CONTACT_ROLES and in_contact(gap)
        row["proximity"] = side and th.PROXIMITY_MIN_MM < gap <= th.PROXIMITY_MAX_MM
        row["in_window"] = row["proximity"] if side else in_contact(gap)
        row["reason"] = "in_window" if row["in_window"] else "outside_window"
    else:
        index = np.argmin(distance)
        row["reason"] = "reverse_side" if inside.any() else "outside_bounds"
        if inside.any():
            index = np.argmin(np.where(inside, distance, np.inf))
    if surface.component:
        box = furniture.box(surface.component)
        row["box_signed_mm"] = float(box_signed_distance(points[index], box) * 1000)
    projection = points[index].copy()
    projection[surface.axis] = surface.offset
    row.update(projection_m=projection.tolist(), witness_rectangle_mm=float(distance[index] * 1000),
               vertex_id=int(ids[index]), skin_m=points[index].tolist(),
               landing_m=landing[index].tolist(), inside=bool(inside[index]),
               allowed_side=bool(allowed[index]), normal_gap_mm=float(gap_m[index] * 1000))
    return row


def interaction_surfaces(furniture):
    """R1-B registered faces plus the mirrored proximity band."""
    side = furniture.by_name("lateral_outside")
    opposite = furniture.box(side.component)["min" if furniture.side_sign == 1 else "max"][0]
    mirrored = replace(side, name="lateral_outside_mirror", offset=opposite,
                       normal_sign=-furniture.side_sign)
    return (*furniture.regions, mirrored)


def measure_surfaces(vertices, regions, furniture):
    samples = np.asarray(vertices, dtype=float)
    return {
        surface.name: {part: measure_surface(samples, ids, surface, part, furniture)
                       for part, ids in regions.items()}
        for surface in interaction_surfaces(furniture)
    }


def gaps_from_evidence(evidence):
    gaps = {}
    for parts in evidence.values():
        for part, row in parts.items():
            role = row["role"]
            if role == "ground":
                continue
            values = gaps.setdefault(role, {})
            best = values.setdefault(part, None)
            value = row["gap_mm"]
            if value is not None and (best is None or value < best):
                values[part] = value
    return gaps


def role_gaps(vertices, body, furniture):
    return gaps_from_evidence(measure_surfaces(vertices, body_regions(body), furniture))


def contact_set(gaps):
    return {(part, role): gap for role in CONTACT_ROLES
            for part, gap in gaps.get(role, {}).items() if in_contact(gap)}


def orientation(vertices, body, furniture):
    """Coarse placement relative to the support plane: above, beside or below."""
    support = furniture.by_role("support")[0]
    regions = body_regions(body)
    torso = np.asarray(vertices, dtype=float)[regions["torso"]]
    offset_mm = 1000.0 * float(torso[:, support.axis].mean() - support.offset)
    if offset_mm > ABOVE_BELOW_MM:
        return "above", round(offset_mm, 3)
    if offset_mm < -ABOVE_BELOW_MM:
        return "below", round(offset_mm, 3)
    return "beside", round(offset_mm, 3)


def posture(pose_deg):
    """Coarse posture bucket from measured joint angles.

    On the neutral template knee flexion is +X and hip flexion is -X, measured
    by forward kinematics rather than assumed.
    """
    pose_deg = np.asarray(pose_deg, dtype=float)
    knee = 0.5 * float(pose_deg[4, 0] + pose_deg[5, 0])
    hip = -0.5 * float(pose_deg[1, 0] + pose_deg[2, 0])
    torso_pitch = float(pose_deg[3, 0])
    if abs(torso_pitch) >= 45.0:
        return "reclined"
    if knee >= 110.0 and hip >= 90.0:
        return "squat"
    return "upright"


def signature(vertices, pose_deg, body, furniture, modality, *, evidence=None):
    """Build the comparable signature. `modality` is supplied by the verifier."""
    if evidence is None:
        evidence = measure_surfaces(vertices, body_regions(body), furniture)
    gaps = gaps_from_evidence(evidence)
    pairs = contact_set(gaps)
    direction, offset_mm = orientation(vertices, body, furniture)
    return {
        "m": modality,
        "c": tuple(sorted(pairs)),
        "a": direction,
        "p": posture(pose_deg),
        "detail": {"pairs_mm": {f"{body_name}@{role}": gap
                                for (body_name, role), gap in sorted(pairs.items())},
                   "all_gaps_mm": gaps,
                   "support_offset_mm": offset_mm},
    }


def mirror_class(sig):
    """Canonical representative of a signature and its sagittal mirror.

    `beside` already absorbs front/back and left/right, so the mirror leaves
    the orientation alone and only swaps left/right body regions.
    """
    direct = tuple(sorted(sig["c"]))
    reflected = tuple(sorted((MIRROR_REGION[name], role) for name, role in sig["c"]))
    return (sig["m"], min(direct, reflected), sig["a"], sig["p"])


def is_mirror_of(first, second):
    return mirror_class(first) == mirror_class(second)
