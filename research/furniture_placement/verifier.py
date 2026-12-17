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
from .signature import CONTACT_VERSION, measure_surfaces, mirror_class, signature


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
    return None if best is None else 1000.0 * best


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

    regions = body_regions(body)
    self_hits = self_intersection_pairs(vertices, faces, vertex_regions=regions)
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

    evidence = measure_surfaces(vertices, regions, furniture)
    nearest = _closest_furniture_gap(vertices, furniture)
    checks = _class_checks(spec, evidence, nearest, reasons)

    sig = signature(vertices, degrees, body, furniture, spec["m"], evidence=evidence)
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
                      "nearest_gap_mm": round(nearest, 3) if nearest is not None else None},
        "self_intersection": {"total_pairs": self_total, "by_pair": self_hits},
        "joint_limits": {"violations": violations, "margin_deg": th.JOINT_LIMIT_MARGIN_DEG},
        "ground": ground,
        "gaps_mm_by_role": sig["detail"]["all_gaps_mm"],
        "contact_version": CONTACT_VERSION,
        "surface_evidence": evidence,
        "contact_checks": checks,
        "signature": {"m": sig["m"], "c": [list(pair) for pair in sig["c"]],
                      "a": sig["a"], "p": sig["p"], "detail": sig["detail"]},
        "mirror_class": list(mirror_class(sig)),
    }
    return Verdict(not reasons, tuple(reasons), report)


def _require_contact(evidence, mode, surfaces, parts, high_mm):
    """Quantify over parts, allowing any listed face for each individual part."""
    observations = {}
    for part in parts:
        rows = [evidence[surface].get(part) for surface in surfaces]
        usable = [row for row in rows if row and row["sample_count"]]
        valid = [row for row in usable if row["gap_mm"] is not None]
        best = min(valid, key=lambda row: row["gap_mm"], default=None)
        observations[part] = {
            "sampled": bool(usable),
            "surface": best["surface_id"] if best else None,
            "gap_mm": best["gap_mm"] if best else None,
            "met": bool(best and best["contact"] and best["gap_mm"] <= high_mm),
        }
    hits = [row["met"] for row in observations.values()]
    if mode == "ALL":
        passed = all(hits)
    elif mode == "ANY":
        passed = any(hits)
    elif mode == "FORBIDDEN":
        passed = not any(hits) and all(row["sampled"] for row in observations.values())
    else:
        raise ValueError(f"Unknown contact mode {mode}")
    return {"mode": mode, "surfaces": list(surfaces), "parts": observations, "passed": passed}


def _class_checks(spec, evidence, nearest, reasons):
    """Geometric evidence only. Collision and joint-limit vetoes are independent."""
    checks = []
    name = spec["id"]
    if name in ("sit_seat", "lean_back", "touch_back"):
        mode = "FORBIDDEN" if name == "touch_back" else "ALL"
        seat = _require_contact(evidence, mode, ("seat_top",), th.LOAD_REGIONS["seat"],
                                th.CONTACT_GAP_HIGH_MM)
        checks.append(seat)
        if not seat["passed"]:
            if mode == "FORBIDDEN":
                loaded = any(row["met"] for row in seat["parts"].values())
                reasons.append("incidental_but_seat_is_loaded" if loaded else "seat_support_unverifiable")
            else:
                reasons.append("not_supported_by_seat")

    if name == "lean_back":
        back = _require_contact(evidence, "ALL", ("backrest_front",), spec["required"],
                                min(th.CONTACT_GAP_HIGH_MM, th.BACK_LOAD_MAX_MM))
        checks.append(back)
        if not back["passed"]:
            reasons.append("backrest_front_contact_required")
    elif name == "touch_back":
        hands = _require_contact(evidence, "ANY", ("backrest_front", "backrest_top"),
                                 spec["required"], th.INCIDENTAL_MAX_MM)
        checks.append(hands)
        if not hands["passed"]:
            if any(row["gap_mm"] is not None for row in hands["parts"].values()):
                reasons.append("incidental_gap_too_large")
            else:
                reasons.append("no_back_contact_candidate")
    elif name == "stand_beside":
        sides = ("lateral_outside", "lateral_outside_mirror")
        side_gap = min((row["gap_mm"] for side in sides for row in evidence[side].values()
                        if row["gap_mm"] is not None), default=None)
        for target, gap in (("whole_mesh", nearest), ("side", side_gap)):
            passed = gap is not None and th.PROXIMITY_MIN_MM < gap <= th.PROXIMITY_MAX_MM
            checks.append({"mode": "PROXIMITY", "target": target, "gap_mm": gap, "passed": passed})
            if not passed:
                if target == "side":
                    reasons.append("not_beside_the_furniture")
                elif gap is None:
                    reasons.append("no_furniture_geometry")
                else:
                    reasons.append(f"proximity_gap_out_of_band:{gap:.3f}mm")
    elif name != "sit_seat":
        raise ValueError(f"Unknown interaction {name}")
    return checks
