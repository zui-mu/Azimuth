"""Frozen Expanded and Placement R1-B signature/2 and verifier predicates."""
from dataclasses import replace
from hashlib import sha256

import numpy as np

from azimuth.furniture.chair import boxes_of
from azimuth.human.contact_sites import placement_sites
from azimuth.human.regions import body_regions


def witness(v, ids, surface, name, part, furniture, *, expanded=False):
    """A bounded normal projection for the decision, Euclidean witness even on misses."""
    points = np.asarray(v[ids], float)
    axis = surface.axis
    role = ("side" if surface.virtual else "ground" if surface.component is None
            else "support" if surface.component == "seat" else "back")
    gap = (points[:, axis]-surface.offset) * surface.sign
    landing = points.copy()
    landing[:, axis] = surface.offset
    inside = np.ones(len(ids), dtype=bool)
    if surface.limits:
        for j, interval in zip([j for j in range(3) if j != axis], surface.limits, strict=True):
            landing[:, j] = np.clip(points[:, j], *interval)
            inside &= landing[:, j] == points[:, j]
    low, high = (5., 50.) if surface.virtual else (-.1, 5.)
    for bound in (low, high):
        gap[points[:, axis] == surface.offset + surface.sign*(bound/1000)] = bound/1000
    valid = inside if expanded else inside & (gap >= (0 if surface.virtual else -.0001))
    close = valid & ((gap > .005) if surface.virtual else (gap >= -.0001)) & (gap <= high/1000)
    eligible = np.flatnonzero(valid)
    row = dict(part=part, component=surface.component, surface_id=name, role=role,
               normal_sign=surface.sign, sample_count=len(ids), inside_count=int(inside.sum()),
               valid_ids=ids[eligible].tolist(), gap_mm=None, contact=False, proximity=False,
               reason="no_samples", close_count=int(close.sum()), fraction=float(close.mean()) if len(ids) else None,
               window_mm=[low, high], sample_sha256=sha256(ids.astype("<i8").tobytes()).hexdigest())
    if not len(ids):
        return row
    distance = np.linalg.norm(points-landing, axis=1)
    if len(eligible):
        i = eligible[np.argmin(gap[eligible])]
        mm = float(gap[i]*1000)
        row.update(gap_mm=mm, contact=role in ("support", "back") and low <= mm <= high,
                   proximity=surface.virtual and low < mm <= high, display_mm=round(mm, 3))
        reason = "in_window" if close[i] else "outside_window"
    else:
        i = np.argmin(np.where(inside, distance, np.inf)) if inside.any() else np.argmin(distance)
        reason = "reverse_side" if inside.any() else "outside_bounds"
    hit = surface.query(points[i])
    projection = points[i].copy()
    projection[axis] = surface.offset
    row.update(vertex_id=int(ids[i]), skin_m=points[i].tolist(), landing_m=list(hit.nearest),
               projection_m=projection.tolist(), normal_gap_mm=float(gap[i]*1000),
               rectangle_mm=float(distance.min()*1000), witness_rectangle_mm=hit.distance*1000,
               box_signed_mm=float(furniture.box_distance(surface.component, points[i], signed=True)*1000)
               if surface.component else None, inside=bool(inside[i]), in_window=bool(close[i]),
               allowed_side=bool(gap[i] >= (0 if surface.virtual else -.0001)), reason=reason)
    return row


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


def _class_checks(name, evidence, nearest, reasons):
    """Geometric evidence only. Collision and joint-limit vetoes are independent."""
    checks = []
    if name in ("sit_seat", "lean_back", "touch_back"):
        mode = "FORBIDDEN" if name == "touch_back" else "ALL"
        seat = _require_contact(evidence, mode, ("seat_top",), ("left_thigh", "right_thigh"),
                                5.)
        checks.append(seat)
        if not seat["passed"]:
            if mode == "FORBIDDEN":
                loaded = any(row["met"] for row in seat["parts"].values())
                reasons.append("incidental_but_seat_is_loaded" if loaded else "seat_support_unverifiable")
            else:
                reasons.append("not_supported_by_seat")

    if name == "lean_back":
        back = _require_contact(evidence, "ALL", ("backrest_front",), ("torso",),
                                min(5., 8.))
        checks.append(back)
        if not back["passed"]:
            reasons.append("backrest_front_contact_required")
    elif name == "touch_back":
        hands = _require_contact(evidence, "ANY", ("backrest_front", "backrest_top"),
                                 ("left_hand", "right_hand"), 5.)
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
            passed = gap is not None and 5. < gap <= 50.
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


def placement(v, body, furniture, task, compat, checks):
    sites = placement_sites(body)
    planes = dict(furniture.planes)
    side = planes["lateral_outside"]
    opposite = boxes_of(furniture.chair)[side.component][0 if side.sign == 1 else 1][0]
    planes["lateral_outside_mirror"] = replace(side, sign=-side.sign, offset=opposite)
    evidence = {name: {k: witness(v, ids, face, name, k, furniture) for k, ids in sites.items()}
                for name, face in planes.items()}
    reasons = []
    groups = _class_checks(task, evidence, compat["nearest_raw_mm"], reasons)
    offset = float((v[sites["torso"], 2].astype(float).mean() - planes["seat_top"].offset)*1000)
    if task in ("sit_seat", "lean_back") and offset < -100:
        reasons.append("load_but_positioned_below")
    legacy = []
    for k in ("triangles", "samples"):
        if checks[k]["status"] == "FAIL":
            if k == "triangles":
                names = sorted(n for n, count in checks[k]["raw"].items() if count)
                legacy.append(f"furniture_intersection:{','.join(names)}")
            else:
                legacy.append(f"furniture_penetration:{checks[k]['decision_value']:.3f}mm")
    sat = checks["placement_pairs"]
    if sat["total_pairs"]:
        worst = max(sat["by_pair"], key=sat["by_pair"].get)
        legacy.append(f"self_intersection:{sat['total_pairs']}pairs:{worst}")
    limits = checks["joint_limits"].get("placement")
    if limits is None:
        legacy.append("missing_limits")
    elif limits["violations"]:
        bad = limits["violations"]
        legacy.append(f"joint_limit:{len(bad)}:joint{bad[0]['joint']}.{bad[0]['axis']}")
    if checks["ground"]["status"] == "FAIL":
        legacy.append(f"ground_penetration:{checks['ground']['decision_value']:.3f}mm")
    legacy.extend(reasons)
    return dict(status="FAIL" if reasons else "PASS", task=task, sets=groups, reasons=reasons,
                evidence=evidence, placement_reasons=legacy, historical_pass=not legacy,
                torso_offset_mm=float(offset), atlas="placement/1", surfaces="chair_regions/1",
                back_nominal_mm=8., effective_mm=5., side_open_low_mm=5., side_max_mm=50.)


def expanded(v, body, furniture, compat):
    seat = furniture.planes["seat_top"]
    evidence = {side: witness(v, groups["seat"], seat, "seat_top", side+"_seat",
                              furniture, expanded=True)
                for side, groups in body_regions(body.template).items()}
    # Original float32 minimum (including negative gaps) owns the compatibility decision.
    gaps = compat["final"]["seat_gap_mm"]
    sides = {s: g is not None and -.1 <= g <= 5 for s, g in gaps.items()}
    return dict(status="PASS" if compat["seat_supported"] else "FAIL",
                minimum_mm=compat["seat_gap_mm"], historical_mm=gaps, sides=sides,
                bilateral=all(sides.values()), evidence=evidence, atlas="native_geometry_thresholds_v1")
