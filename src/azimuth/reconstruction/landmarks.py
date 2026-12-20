"""Anatomical sides only. No screen ordering or hand-root substitution."""
from typing import NamedTuple

from azimuth.human.skeleton import JOINT_INDEX, JOINT_NAMES

VERSION = "landmarks/1"
SIDES = ("left", "right")
BODY = tuple(f"{s}_{part}" for part in ("shoulder", "elbow", "wrist", "hip", "knee", "ankle")
             for s in SIDES)
MEDIA_PIPE = (11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28)
UNIFIED = ("left_heel", "left_forefoot", "right_heel", "right_forefoot") + tuple(
    f"{s}_{part}" for part in ("ankle", "knee", "hip", "shoulder", "elbow", "body_wrist",
                               "hand_wrist", "index_mcp", "pinky_mcp") for s in SIDES)
DW22 = (19, 17, 22, 20, 15, 16, 13, 14, 11, 12, 5, 6, 7, 8, 9, 10, 91, 112, 96, 117, 108, 129)
BODY_ALIAS = {"left_body_wrist": "left_wrist", "right_body_wrist": "right_wrist"}


class Landmark(NamedTuple):
    name: str
    source_index: int
    side: str
    kind: str
    native_index: int | None
    relation: str


def mapping(source):
    if source == "smplx":
        return tuple(Landmark(n, i, {"L": "left", "R": "right"}.get(n.split(".")[-1], "center"),
                              "anatomical_joint", i, "exact") for i, n in enumerate(JOINT_NAMES))
    if source == "dwpose":
        known = {p.source_index: p for p in mapping("unified")}
        return tuple(known.get(i, Landmark(f"dwpose_{i}", i, "unknown", "detector_landmark",
                                           None, "unverified")) for i in range(133))
    if source == "palm":
        return tuple(Landmark(s + "_palm", i, s, "composite_landmark", None, "no_vertex_binding")
                     for i, s in enumerate(SIDES))
    names, indices = {"expanded": (BODY[:6], range(6)), "pilot": (BODY, range(5, 17)),
                      "mediapipe": (BODY, MEDIA_PIPE), "unified": (UNIFIED, DW22)}[source]
    rows = []
    for name, index in zip(names, indices, strict=True):
        side = name.split("_")[0]
        target = BODY_ALIAS.get(name, name)
        if target in BODY:
            kind, native, relation = "joint_proxy", JOINT_INDEX[target], "approximate"
        elif name.endswith(("heel", "forefoot")):
            kind, native, relation = "surface_landmark", None, "requires_skin"
        else:
            kind, native, relation = "detector_landmark", None, "distinct_hand_point"
        rows.append(Landmark(name, index, side, kind, native, relation))
    return tuple(rows)


_PILOT = mapping("pilot")


def require_body12(obs):
    """Positional consumers require Pilot DWPose proxies in their original order."""
    raw = obs.raw
    if (raw.mapping_version != VERSION
            or not raw.detector_version.startswith("DWPose/")
            or raw.names != tuple(p.name for p in _PILOT)
            or raw.source_indices != tuple(p.source_index for p in _PILOT)
            or raw.sides != tuple(p.side for p in _PILOT)):
        raise ValueError("Expected standard Pilot DWPose Body12 identities and column order")
