"""The independent verifier: the only arbiter of whether a placement is valid.

It re-derives the mesh from pose and translation and never reads the
generator's objective, so a generator cannot pass by improving its own loss.
"""

from dataclasses import dataclass

import numpy as np
import torch

from azimuth.collision import self_intersection_pairs, triangle_box_hits
from azimuth.geometry import box_signed_distance

from . import thresholds as th
from .regions import body_regions
from .signature import mirror_class, role_gaps, signature


@dataclass(frozen=True)
class Verdict:
    ok: bool
    reasons: tuple
    report: dict


def forward_mesh(body, pose, translation):
    """Run the body model once. The verifier's only source of geometry."""
    pose = torch.as_tensor(np.asarray(pose, dtype=np.float32))
    translation = torch.as_tensor(np.asarray(translation, dtype=np.float32).reshape(3))
    if pose.shape != (55, 3):
        raise ValueError("Expected a 55 x 3 native axis-angle pose")
    vertices, joints = body(pose, translation, mesh=True)
    return vertices.detach().numpy(), joints.detach().numpy()


def _penetration(vertices, faces, furniture):
    """Triangle hits and sampled depth against every furniture component box.

    Sampled depth uses the assess_mesh convention: mesh vertices, edge
    midpoints and face centroids, measured by signed distance.
    """
    triangles = vertices[faces]
    midpoints = ((triangles + np.roll(triangles, -1, axis=1)) * 0.5).reshape(-1, 3)
    samples = np.concatenate([vertices, midpoints, triangles.mean(axis=1)])
    hits, depth = {}, {}
    for box in furniture.cad["collision_boxes"]:
        hits[box["name"]] = int(triangle_box_hits(triangles, box["min"], box["max"]))
        depth[box["name"]] = round(
            1000.0 * max(0.0, -float(box_signed_distance(samples, box).min())), 3)
    return hits, depth


def _ground(vertices, furniture):
    lowest = float(vertices[:, 2].min())
    return {"minimum_gap_mm": round(1000.0 * (lowest - furniture.floor_z), 3),
            "penetration_mm": round(max(0.0, 1000.0 * (furniture.floor_z - lowest)), 3)}


def _closest_furniture_gap(vertices, furniture):
    best = None
    for box in furniture.cad["collision_boxes"]:
        gap = float(box_signed_distance(vertices, box).min())
        best = gap if best is None else min(best, gap)
    return None if best is None else round(1000.0 * best, 3)


def _require_contact(gaps_per_region, role, names):
    """Smallest gap of the named body regions to one furniture role."""
    measured = [gaps_per_region.get(role, {}).get(name) for name in names]
    usable = [value for value in measured if value is not None]
    return None if not usable else min(usable)


def verify(pose, translation, body, furniture, limits, spec):
    """Return a Verdict. `spec` is one row of thresholds.SPECS."""
    vertices, joints = forward_mesh(body, pose, translation)
    faces = np.asarray(body.faces)
    reasons = []

    hits, depth = _penetration(vertices, faces, furniture)
    intersected = {name: count for name, count in hits.items() if count}
    if intersected:
        reasons.append(f"furniture_intersection:{','.join(sorted(intersected))}")
    deepest = max(depth.values(), default=0.0)
    if deepest > th.MAX_PENETRATION_MM:
        reasons.append(f"furniture_penetration:{deepest:.3f}mm")

    self_hits = self_intersection_pairs(vertices, faces)
    self_total = sum(self_hits.values())
    if self_total:
        worst = max(self_hits.items(), key=lambda item: item[1])
        reasons.append(f"self_intersection:{self_total}pairs:{worst[0]}")

    degrees = np.degrees(np.asarray(pose, dtype=float))
    violations = limits.violations(degrees, margin_deg=th.JOINT_LIMIT_MARGIN_DEG)
    if violations:
        first = violations[0]
        reasons.append(f"joint_limit:{len(violations)}:joint{first['joint']}.{first['axis']}")

    ground = _ground(vertices, furniture)
    if ground["penetration_mm"] > th.MAX_GROUND_PENETRATION_MM:
        reasons.append(f"ground_penetration:{ground['penetration_mm']:.3f}mm")

    gaps = role_gaps(vertices, body, furniture)
    nearest = _closest_furniture_gap(vertices, furniture)
    _class_checks(spec, gaps, nearest, reasons)

    sig = signature(vertices, degrees, body, furniture, spec["m"])
    if spec["m"] == "load" and sig["a"] == "below":
        reasons.append("load_but_positioned_below")

    report = {
        "thresholds_version": th.THRESHOLDS_VERSION,
        "spec_id": spec["id"],
        "verdict": "pass" if not reasons else "reject",
        "reasons": reasons,
        "furniture": {"intersecting_triangles": hits,
                      "sampled_penetration_mm": {name: round(value, 3)
                                                 for name, value in depth.items()},
                      "nearest_gap_mm": nearest},
        "self_intersection": {"total_pairs": self_total, "by_pair": self_hits},
        "joint_limits": {"violations": violations, "margin_deg": th.JOINT_LIMIT_MARGIN_DEG},
        "ground": ground,
        "gaps_mm_by_role": gaps,
        "signature": {"m": sig["m"], "c": [list(pair) for pair in sig["c"]],
                      "a": sig["a"], "p": sig["p"], "detail": sig["detail"]},
        "mirror_class": list(mirror_class(sig)),
    }
    return Verdict(not reasons, tuple(reasons), report)


def _class_checks(spec, gaps, nearest, reasons):
    """Apply the acceptance rule for one interaction class."""
    if spec["m"] == "load":
        role = spec["contact"]
        best = _require_contact(gaps, role, spec["required"])
        if best is None:
            reasons.append(f"no_{role}_contact_candidate")
        elif not th.CONTACT_GAP_LOW_MM <= best <= th.CONTACT_GAP_HIGH_MM:
            reasons.append(f"{role}_gap_out_of_band:{best:.3f}mm")
        if spec["id"] == "lean_back":
            seat = _require_contact(gaps, "support", th.LOAD_REGIONS["seat"])
            if seat is None or seat > th.CONTACT_GAP_HIGH_MM:
                reasons.append("not_supported_by_seat")
            if best is not None and best > th.BACK_LOAD_MAX_MM:
                reasons.append(f"back_not_loaded:{best:.3f}mm")
        if spec["id"] == "squat_seat":
            support = _require_contact(gaps, "support", ("left_foot", "right_foot"))
            if support is None or support > th.CONTACT_GAP_HIGH_MM:
                reasons.append("feet_not_on_support")
    elif spec["m"] == "incidental":
        role = spec["contact"]
        hands = _require_contact(gaps, role, spec["required"])
        if hands is None:
            reasons.append(f"no_{role}_contact_candidate")
        elif hands > th.INCIDENTAL_MAX_MM:
            reasons.append(f"incidental_gap_too_large:{hands:.3f}mm")
        seat = _require_contact(gaps, "support", th.LOAD_REGIONS["seat"])
        if seat is not None and seat <= th.CONTACT_GAP_HIGH_MM:
            reasons.append("incidental_but_seat_is_loaded")
    else:
        if nearest is None:
            reasons.append("no_furniture_geometry")
        elif not th.PROXIMITY_MIN_MM < nearest <= th.PROXIMITY_MAX_MM:
            reasons.append(f"proximity_gap_out_of_band:{nearest:.3f}mm")
        if spec.get("aside") and "side" in gaps:
            side = _require_contact(gaps, "side", tuple(gaps["side"]))
            if side is None or not th.PROXIMITY_MIN_MM < side <= th.PROXIMITY_MAX_MM:
                reasons.append("not_beside_the_furniture")
