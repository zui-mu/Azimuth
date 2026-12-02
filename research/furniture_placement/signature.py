"""Compute the interaction signature S = (M, C, A, P) from a forward-run mesh.

The signature is what "a different kind of interaction" means. It is computed
in the furniture frame, so a rigid motion of (body, furniture) together does
not change it. Mirror images are merged because "sit the same way on the left"
and "on the right" are one kind, while a forward sit and a reverse straddle
stay apart. That is only self-consistent if front/back and left/right live in
the contact set rather than in a yaw angle.
"""

import numpy as np

from azimuth.geometry import box_signed_distance

from .regions import body_regions

MODALITIES = ("load", "incidental", "proximity")
ORIENTATIONS = ("above", "beside", "below")
POSTURES = ("upright", "squat", "reclined", "inverted", "kneeling")

# Gap band, in millimetres, that counts as contact with a furniture role.
CONTACT_BAND_MM = 5.0
# Centroid offset from the support plane that separates above from below.
ABOVE_BELOW_MM = 100.0
CONTACT_ROLES = ("support", "back", "side")

MIRROR_REGION = {
    "torso": "torso", "head": "head",
    "left_upper_arm": "right_upper_arm", "right_upper_arm": "left_upper_arm",
    "left_forearm": "right_forearm", "right_forearm": "left_forearm",
    "left_hand": "right_hand", "right_hand": "left_hand",
    "left_thigh": "right_thigh", "right_thigh": "left_thigh",
    "left_calf": "right_calf", "right_calf": "left_calf",
    "left_foot": "right_foot", "right_foot": "left_foot",
}


def role_gaps(vertices, body, furniture):
    """Smallest signed gap, in millimetres, per body region and furniture role.

    A role made of several boxes takes the minimum over those boxes, so a part
    overlapping any component of that role counts as meeting the role.
    """
    regions = body_regions(body)
    samples = np.asarray(vertices, dtype=float)
    gaps = {}
    for role in CONTACT_ROLES:
        members = [region for region in furniture.regions if region.role == role]
        if not members:
            continue
        distances = None
        for member in members:
            box = furniture.box(member.component)
            signed = box_signed_distance(samples, box)
            distances = signed if distances is None else np.minimum(distances, signed)
        per_region = {}
        for name, ids in regions.items():
            if len(ids):
                per_region[name] = round(1000.0 * float(distances[ids].min()), 3)
        gaps[role] = per_region
    return gaps


def contact_set(gaps):
    """Body region / role pairs whose gap falls inside the contact band."""
    pairs = {}
    for role, per_region in gaps.items():
        for name, gap in per_region.items():
            if -CONTACT_BAND_MM <= gap <= CONTACT_BAND_MM:
                pairs[(name, role)] = gap
    return pairs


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


def signature(vertices, pose_deg, body, furniture, modality):
    """Build the comparable signature. `modality` is supplied by the verifier."""
    gaps = role_gaps(vertices, body, furniture)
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
