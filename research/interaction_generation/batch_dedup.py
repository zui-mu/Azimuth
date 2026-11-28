"""Deterministic de-duplication of accepted static poses and CAD placements.

Inputs use SMPL-X joint order in CAD metres with +Z up. The pelvis is joint 0.
Local pose uses yaw-normalized anatomical joint offsets of unit bone length.
This keeps sagittal lean and left/right articulation while controlling for
shape proportions. The head and finger orientation do not enter the score.
Optional native q and t are archival fields. The supplied joints are used
for both matching layers.
"""

from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np


_CATEGORIES = {"sit", "squat", "stand_brace"}
_INACTIVE_ROLES = {"clearance", "free", "unknown"}
_SEMANTIC_ALIASES = {
    "bench_surface": "bench_top",
    "floor": "ground",
    "back": "backrest",
    "work_surface": "tabletop",
    "table_top": "tabletop",
}

# Label, SMPL-X endpoints, anatomical group, RMS weight.
_LINKS = (
    ("pelvis_line", 1, 2, "axial", 1.6),
    ("shoulder_line", 16, 17, "axial", 1.6),
    ("trunk", 0, 12, "axial", 1.6),
    ("left_thigh", 1, 4, "lower", 1.6),
    ("right_thigh", 2, 5, "lower", 1.6),
    ("left_shank", 4, 7, "lower", 1.6),
    ("right_shank", 5, 8, "lower", 1.6),
    ("left_foot", 7, 10, "foot", .4),
    ("right_foot", 8, 11, "foot", .4),
    ("left_upper_arm", 16, 18, "upper", .75),
    ("right_upper_arm", 17, 19, "upper", .75),
    ("left_forearm", 18, 20, "upper", .75),
    ("right_forearm", 19, 21, "upper", .75),
)
_NAMES = tuple(row[0] for row in _LINKS)
_BASE = np.array([row[1] for row in _LINKS])
_TIP = np.array([row[2] for row in _LINKS])
_WEIGHTS = np.array([row[4] for row in _LINKS])
_GROUPS = np.array([row[3] for row in _LINKS])
_BENDS = (
    ("left_knee", "left_thigh", "left_shank"),
    ("right_knee", "right_thigh", "right_shank"),
    ("left_elbow", "left_upper_arm", "left_forearm"),
    ("right_elbow", "right_upper_arm", "right_forearm"),
)
_BEND_BASE = [_NAMES.index(row[1]) for row in _BENDS]
_BEND_TIP = [_NAMES.index(row[2]) for row in _BENDS]

_POSE_LIMITS = {
    "weighted_rms_deg": 12.,
    "max_axial_deg": 16.,
    "max_lower_deg": 18.,
    "max_foot_deg": 25.,
    "max_upper_deg": 24.,
    "max_knee_flex_deg": 20.,
    "max_elbow_flex_deg": 28.,
}
_PLACEMENT_LIMITS = {"root_delta_m": .075, "yaw_delta_deg": 12., "same_surface_instances": True}
_ROUNDING_TOLERANCE = 1e-9


@dataclass(frozen=True)
class _Candidate:
    case_id: str | int
    index: int
    category: str
    topology: tuple
    instances: tuple
    root: np.ndarray
    yaw: float
    heading_source: str
    directions: np.ndarray
    bends: np.ndarray


@dataclass
class _Placement:
    representative: _Candidate
    members: list = field(default_factory=list)


@dataclass
class _Cluster:
    representative: _Candidate
    placements: list = field(default_factory=list)
    members: list = field(default_factory=list)


def _angles(first, second):
    dot = np.einsum("ij,ij->i", first, second)
    cross = np.linalg.norm(np.cross(first, second), axis=1)
    return np.degrees(np.arctan2(cross, dot))


def _string(row, key):
    value = row.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Expected a nonempty {key} for pose de-duplication.")
    return value


def _contacts(rows):
    if not isinstance(rows, (list, tuple)):
        raise ValueError("Expected a list of contact mappings.")
    instances = set()
    for row in rows:
        if not isinstance(row, Mapping):
            raise ValueError("Expected a contact mapping.")
        role = _string(row, "role")
        if role in _INACTIVE_ROLES:
            continue
        if role not in {"touch", "support"}:
            raise ValueError(f"Unsupported contact role {role!r}.")
        part = _string(row, "body_part")
        semantic = _string(row, "semantic")
        semantic = _SEMANTIC_ALIASES.get(semantic, semantic)
        instances.add((part, semantic, role, _string(row, "surface")))
    return tuple(sorted({item[:3] for item in instances})), tuple(sorted(instances))


def _features(row, index):
    if not isinstance(row, Mapping):
        raise ValueError("Expected a candidate mapping.")
    case_id = row.get("id")
    if isinstance(case_id, (bool, np.bool_)) or not isinstance(case_id, (str, int, np.integer)):
        raise ValueError("Candidate ID must be a string or integer.")
    if isinstance(case_id, str) and not case_id.strip():
        raise ValueError("Candidate ID cannot be empty.")
    if isinstance(case_id, np.integer):
        case_id = int(case_id)
    category = _string(row, "category")
    if category not in _CATEGORIES:
        raise ValueError(f"Unsupported static pose category {category!r}.")
    try:
        joints = np.asarray(row.get("joints_m"), dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError("Expected numeric SMPL-X joints in CAD metres.") from exc
    if (joints.ndim != 2 or joints.shape[1] != 3 or len(joints) <= int(_TIP.max())
            or not np.isfinite(joints).all()):
        raise ValueError("Expected finite (N, 3) SMPL-X joints including the first 22.")
    topology, instances = _contacts(row.get("contacts"))

    right = (joints[2] - joints[1])[:2]
    heading_source = "pelvis_line"
    if np.linalg.norm(right) < 1e-8:
        right = (joints[17] - joints[16])[:2]
        heading_source = "shoulder_line"
    if np.linalg.norm(right) < 1e-8:
        raise ValueError(f"Candidate {case_id!r} has no usable heading.")
    yaw = float(np.arctan2(right[1], right[0]))
    c, s = np.cos(yaw), np.sin(yaw)
    basis = np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])
    local = (joints - joints[0]) @ basis
    offsets = local[_TIP] - local[_BASE]
    lengths = np.linalg.norm(offsets, axis=1)
    if np.any(lengths < 1e-8):
        raise ValueError(f"Candidate {case_id!r} has a degenerate anatomical segment.")
    directions = offsets / lengths[:, None]
    bends = _angles(directions[_BEND_BASE], directions[_BEND_TIP])
    return _Candidate(case_id, index, category, topology, instances, joints[0].copy(),
                      yaw, heading_source, directions, bends)


def _reference(other):
    return {"representative_id": other.case_id, "representative_index": other.index}


def _pose_comparison(item, other):
    angles = _angles(item.directions, other.directions)
    bend_delta = np.abs(item.bends - other.bends)
    measurements = {
        "weighted_rms_deg": float(np.sqrt(np.average(angles**2, weights=_WEIGHTS))),
        **{f"max_{group}_deg": float(angles[_GROUPS == group].max())
           for group in ("axial", "lower", "foot", "upper")},
        "max_knee_flex_deg": float(bend_delta[:2].max()),
        "max_elbow_flex_deg": float(bend_delta[2:].max()),
    }
    failed = [name for name, limit in _POSE_LIMITS.items()
              if measurements[name] > limit + _ROUNDING_TOLERANCE]
    return dict(_reference(other), **measurements, matched=not failed, failed_thresholds=failed,
                segment_deltas_deg=dict(zip(_NAMES, angles.tolist(), strict=True)),
                bend_deltas_deg=dict(zip((row[0] for row in _BENDS), bend_delta.tolist(), strict=True)))


def _placement_comparison(item, other):
    root_delta = float(np.linalg.norm(item.root - other.root))
    delta = item.yaw - other.yaw
    yaw_delta = float(abs(np.degrees(np.arctan2(np.sin(delta), np.cos(delta)))))
    measurements = {"root_delta_m": root_delta, "yaw_delta_deg": yaw_delta}
    failed = [name for name, value in measurements.items()
              if value > _PLACEMENT_LIMITS[name] + _ROUNDING_TOLERANCE]
    same = item.instances == other.instances
    if not same:
        failed.append("surface_instances")
    return dict(_reference(other), **measurements, same_surface_instances=same,
                matched=not failed, failed_thresholds=failed)


def _contact_dicts(items):
    keys = ("body_part", "semantic", "role", "surface")
    return [dict(zip(keys[:len(row)], row, strict=True)) for row in items]


def _pose_id(index):
    return f"pose_{index + 1:04d}"


def _placement_id(cluster, index):
    return f"{_pose_id(cluster)}/placement_{index + 1:04d}"


def _cluster_record(index, cluster):
    rep = cluster.representative
    placements = []
    for place_index, place in enumerate(cluster.placements):
        first = place.representative
        placements.append(dict(
            _reference(first), placement_id=_placement_id(index, place_index),
            root_m=first.root.tolist(), yaw_deg=float(np.degrees(first.yaw)),
            surface_instances=_contact_dicts(first.instances),
            member_ids=[item.case_id for item in place.members],
            member_indices=[item.index for item in place.members]))
    return dict(_reference(rep), cluster_id=_pose_id(index), category=rep.category,
                contact_topology=_contact_dicts(rep.topology),
                member_ids=[item.case_id for item in cluster.members],
                member_indices=[item.index for item in cluster.members], placements=placements)


def deduplicate(candidates):
    """Cluster in input order using fixed, interpretable static-pose tolerances.

    Only accepted candidates should be supplied. Touch and support define
    contact topology. Canonical surfaces determine topology and exact region
    instances contribute to placement. Each check uses the first matching
    fixed representative, with no transitive merging. Placement count includes
    the first placement for each pose cluster. The additional count excludes
    those first placements.
    """
    categories, clusters, by_topology, assignments = set(), [], {}, []
    for index, row in enumerate(candidates):
        item = _features(row, index)
        key = item.category, item.topology
        eligible = by_topology.setdefault(key, [])
        pose_decision = "first_category" if item.category not in categories else "different_contact_topology"
        categories.add(item.category)
        pose_checks = []
        for cluster_index in eligible:
            cluster = clusters[cluster_index]
            checked = _pose_comparison(item, cluster.representative)
            pose_checks.append(checked)
            if checked["matched"]:
                pose_decision = "matched"
                break
        else:
            if pose_checks:
                pose_decision = "different_pose"
            cluster_index = len(clusters)
            cluster = _Cluster(item)
            eligible.append(cluster_index)
            clusters.append(cluster)
        cluster.members.append(item)

        place_checks = []
        for place_index, place in enumerate(cluster.placements):
            checked = _placement_comparison(item, place.representative)
            place_checks.append(checked)
            if checked["matched"]:
                place_decision = "matched"
                break
        else:
            place_index = len(cluster.placements)
            place_decision = "new_placement" if place_checks else "first_placement"
            place = _Placement(item)
            cluster.placements.append(place)
        place.members.append(item)

        assignments.append({
            "candidate_id": item.case_id, "input_index": item.index,
            "category": item.category, "cluster_id": _pose_id(cluster_index),
            "pose_representative_id": cluster.representative.case_id,
            "pose_representative_index": cluster.representative.index,
            "placement_id": _placement_id(cluster_index, place_index),
            "placement_representative_id": place.representative.case_id,
            "placement_representative_index": place.representative.index,
            "heading_source": item.heading_source, "root_m": item.root.tolist(),
            "yaw_deg": float(np.degrees(item.yaw)),
            "contact_topology": _contact_dicts(item.topology),
            "surface_instances": _contact_dicts(item.instances),
            "pose": dict(decision=pose_decision, thresholds=dict(_POSE_LIMITS), comparisons=pose_checks),
            "placement": dict(decision=place_decision, thresholds=dict(_PLACEMENT_LIMITS), comparisons=place_checks),
        })

    placement_count = sum(len(cluster.placements) for cluster in clusters)
    return {
        "category_coverage": len(categories), "categories": sorted(categories),
        "unique_pose_count": len(clusters),
        "placement_variant_count": placement_count,
        "additional_placement_variant_count": placement_count - len(clusters),
        "clusters": [_cluster_record(i, cluster) for i, cluster in enumerate(clusters)],
        "assignments": assignments,
    }
