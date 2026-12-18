"""Verified human landmark registry and explicit pending status."""

from __future__ import annotations

import numpy as np

from azimuth.human.regions import REGION_DEFINITION, REGION_PARTS, body_regions
from azimuth.human.skeleton import CANONICAL_JOINT_INDEX, JOINT_INDEX

JOINT_LANDMARKS = dict(JOINT_INDEX)
VERIFIED_REGION_LANDMARKS = tuple(f"{side}_{part}" for side in ("left", "right") for part in REGION_PARTS)
LANDMARK_STATUS = {
    "joint_centers": "verified_template_joint_centers",
    "seat_contact_vertices": "verified_geometry_region",
    "heel_contact_vertices": "verified_geometry_region",
    "forefoot_contact_vertices": "verified_geometry_region",
    "hand_palm_vertex": "pending_verification",
    "palm_normal_vertex": "pending_verification",
}
HAND_PALM_LANDMARKS = None


def verified_region_landmarks(template):
    regions = body_regions(template)
    return {
        f"{side}_{part}": np.asarray(regions[side][part], dtype=np.int64)
        for side in ("left", "right") for part in REGION_PARTS
    }


def joint_center_index(name):
    if name in JOINT_INDEX:
        return JOINT_INDEX[name]
    if name in CANONICAL_JOINT_INDEX:
        return CANONICAL_JOINT_INDEX[name]
    raise ValueError(f"Unknown joint landmark: {name!r}")


def hand_palm_landmarks():
    raise ValueError("Hand palm vertex landmarks are pending verification; no unverified mapping is fabricated")


__all__ = [
    "JOINT_LANDMARKS", "VERIFIED_REGION_LANDMARKS", "LANDMARK_STATUS", "HAND_PALM_LANDMARKS",
    "verified_region_landmarks", "joint_center_index", "hand_palm_landmarks", "REGION_DEFINITION",
]
