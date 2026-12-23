"""Exact course implementation of historical run_upper development guards.

The scorer is independent of historical training logs/weights: it computes
geometry from direct Regression network predictions and compares only the
frozen development identities (old_validation 123, new_validation 48).
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import combinations
from math import isfinite
from pathlib import Path
from statistics import mean, median

import numpy as np
import torch

from azimuth.core.collision import TRIANGLE_TOLERANCE_M, assess_mesh
from azimuth.prediction.unified._core.contact_model import contact_geometry_inputs
from azimuth.prediction.unified._core.geometry_pilot import parameters
from azimuth.prediction.unified._core.hand_geometry import HandGeometry as _FrozenHandGeometry
from azimuth.solver.refiner.contact_geometry import (
    REGIONS, HandGeometry, checked_region_pairs, triangle_pairs_intersect,
)

SIDES = ("left", "right")
DEV = ("old_validation", "new_validation")
SIZES = {"old_validation": 123, "new_validation": 48}
STATIONS = ("heel", "forefoot")
FLOOR_TOLERANCE_MM = 0.1
SUPPORT_GAP_MAX_MM = 8.0
MAX_SUPPORT_DRIFT_MM = 3.0
MIN_LIFT_MM = 15.0
PAIR_GATES = ("lift_response", "support_drift", "support_grounded", "both_physical", "pair_joint")
CHECKPOINT_STEPS = (300, 600, 900, 1200)
REFERENCE_CONTACT_LIMIT_M = 0.008
PALM_PATCHES = ("heel", "radial", "ulnar")
SIDE_SIGN = {"left": -1.0, "right": 1.0}


def category(asset, sample):
    if "armrests" in asset:
        return "armchair"
    key = Path(sample.furniture).as_posix().lower()
    if "bench" in key:
        return "bench"
    if "bed" in key:
        return "bed"
    return "hard_chair"


def face_regions(body):
    weights = body.weights.detach().cpu().numpy()
    groups = list(REGIONS)
    scores = np.stack([weights[:, indices].sum(axis=1) for indices in REGIONS.values()], axis=1)
    nearest = scores[body.faces].mean(axis=1).argmax(axis=1)
    return {group: body.faces[nearest == index] for index, group in enumerate(groups)}


def physical_pass(geometry):
    gaps = [x for x in geometry["seat_gap_mm"].values() if x is not None]
    return bool(gaps and -0.1 <= min(gaps) <= 5.0 and geometry["ground_penetration_mm"] <= 0.1
                and geometry["maximum_sampled_penetration_mm"] <= 0.1
                and not any(geometry["intersecting_triangles_by_component"].values())
                and not geometry["components_enclosed_by_human_mesh"])


def measure_palms(vertices, asset, regions):
    vertices = np.asarray(vertices)
    result = {}
    for side, patches in regions.items():
        support = asset["armrests"][side]
        centers = {key: vertices[ids].mean(axis=0) for key, ids in patches.items()}
        inside = {key: (support["x"][0] <= point[0] <= support["x"][1]
                        and support["y"][0] <= point[1] <= support["y"][1])
                  for key, point in centers.items()}
        gaps = {key: float((point[2] - support["z"]) * 1000) for key, point in centers.items()}
        normal = np.cross(centers["radial"] - centers["heel"], centers["ulnar"] - centers["heel"])
        normal = normal / np.linalg.norm(normal)
        down = float(-normal[2] * SIDE_SIGN[side])
        near = sum(bool(inside[key] and -0.1 <= value <= 10.0) for key, value in gaps.items())
        result[side] = dict(
            region_gap_mm=gaps, regions_inside=int(sum(inside.values())), regions_near=near,
            contact=bool(near >= 2 and down > 0.5),
            palm_z_m=float(np.mean([point[2] for point in centers.values()])), normal_down=down)
    return result


def hits(vertices, limb_faces, torso_faces):
    a, b = vertices[limb_faces], vertices[torso_faces]
    lo_a, hi_a = a.min(1), a.max(1)
    lo_b, hi_b = b.min(1), b.max(1)
    mask = (hi_b >= lo_a.min(0)).all(1) & (lo_b <= hi_a.max(0)).all(1)
    if not mask.any():
        return 0
    b, lo_b, hi_b, torso_faces = b[mask], lo_b[mask], hi_b[mask], torso_faces[mask]
    mask = (hi_a >= lo_b.min(0)).all(1) & (lo_a <= hi_b.max(0)).all(1)
    a, lo_a, hi_a, limb_faces = a[mask], lo_a[mask], hi_a[mask], limb_faces[mask]
    overlap = np.ones((len(a), len(b)), bool)
    for axis in range(3):
        overlap &= (lo_a[:, None, axis] <= hi_b[None, :, axis] + 1e-8) & (lo_b[None, :, axis] <= hi_a[:, None, axis] + 1e-8)
    i, j = np.nonzero(overlap)
    adjacent = (limb_faces[i, :, None] == torso_faces[j, None, :]).any((1, 2))
    i, j = i[~adjacent], j[~adjacent]
    return int(triangle_pairs_intersect(a[i], b[j]).sum())


def action_pass(pred_joints, ref_joints):
    reference = torch.as_tensor(ref_joints)
    prediction = torch.as_tensor(pred_joints, device=reference.device, dtype=reference.dtype)
    error = (prediction - reference).norm(dim=-1)
    reference_foot_height = reference[10, 2] - reference[11, 2]
    predicted_foot_height = prediction[10, 2] - prediction[11, 2]
    clear_lift_matches = (reference_foot_height.abs() <= 0.035
                          or predicted_foot_height * reference_foot_height.sign() >= 0.012)
    return bool(error[0] <= 0.09 and error[[20, 21]].max() <= 0.15
                and error[[10, 11]].max() <= 0.10 and clear_lift_matches)


def physics(vertices, body, asset):
    result = assess_mesh(vertices, body.faces, asset, body.template)
    collision = (result["ground_penetration_mm"] <= 0.1 and not result["components_enclosed_by_human_mesh"]
                 and not any(result["intersecting_triangles_by_component"].values()))
    gaps = [gap for gap in result["seat_gap_mm"].values() if gap is not None]
    seat = bool(gaps) and -0.1 <= min(gaps) <= 5.0
    foot = [min(result["feet_gap_mm"][side].values()) for side in SIDES]
    return result, collision, seat, foot


def mesh_contact_agreement(vertices, mesh, palm_ids, reference, asset, support, physics_report):
    tolerance_mm = 1000.0 * TRIANGLE_TOLERANCE_M
    foot_limit_mm = 1000.0 * REFERENCE_CONTACT_LIMIT_M
    foot_contacts = {}
    for side in SIDES:
        for part in STATIONS:
            name = f"{side}_{part}"
            region = getattr(mesh, name)
            ref_gap = 1000.0 * (float(reference[region, 2].amin()) - mesh.floor_z)
            if -tolerance_mm <= ref_gap <= foot_limit_mm:
                gap = physics_report["feet_gap_mm"][side][part]
                foot_contacts[name] = bool(gap is not None and -tolerance_mm <= gap <= foot_limit_mm)
    rail_contacts = {}
    if any(support):
        points = torch.as_tensor(vertices)
        indices = mesh.vertex_indices[palm_ids].to(points.device)
        centers = points[indices].reshape(2, 3, -1, 3).mean(dim=2)
        for side, sign, palm, labeled in zip(SIDES, (-1.0, 1.0), centers, support, strict=True):
            if not labeled:
                continue
            rail = asset["armrests"][side]
            low = palm.new_tensor([rail["x"][0], rail["y"][0]])
            high = palm.new_tensor([rail["x"][1], rail["y"][1]])
            inside = ((low <= palm[:, :2]) & (palm[:, :2] <= high)).all(dim=1)
            gap_mm = 1000.0 * (palm[:, 2] - rail["z"])
            near = inside & (-tolerance_mm <= gap_mm) & (gap_mm <= 10.0)
            heel, radial, ulnar = palm
            normal = torch.linalg.cross(radial - heel, ulnar - heel)
            down = -sign * normal[2] / normal.norm().clamp_min(1e-8)
            rail_contacts[side] = bool(near.sum() >= 2 and down > 0.5)
    feet = all(foot_contacts.values())
    rail = all(rail_contacts.values())
    return dict(contact=feet and rail, foot_contact=feet, rail_contact=rail,
                foot_labels=len(foot_contacts), rail_labels=len(rail_contacts),
                foot_regions=foot_contacts, rail_sides=rail_contacts)


def strict_score(sample, vertices, joints, body, hand_measure, regions, body_faces, asset, reference_joints):
    geometry = assess_mesh(vertices, body.faces, asset, body.template)
    palms = measure_palms(vertices, asset, regions)
    hands = hand_measure.score(vertices, asset, palms)
    positive = next((side for side, value in zip(SIDES, sample.rail_contact) if value), None)
    hand_action = f"{positive}_rail_contact" if positive else "no_rail_contact"
    foot_action = f"{sample.lift_side}_lift" if sample.lift_side else "both_planted"
    expected_rail = {side: hand_action == f"{side}_rail_contact" for side in SIDES}
    expected_lifts = {side: foot_action == f"{side}_lift" for side in SIDES}
    feet = geometry["feet_gap_mm"]
    feet_gates = {side: (min(feet[side].values()) >= MIN_LIFT_MM
                         if expected_lifts[side] else all(-0.1 <= gap <= SUPPORT_GAP_MAX_MM for gap in feet[side].values()))
                  for side in SIDES}
    intersections = {f"{a}/{b}": count for a, b in sorted(checked_region_pairs())
                     if (count := hits(vertices, body_faces[a], body_faces[b]))}
    errors = np.linalg.norm(joints[:22] - reference_joints[:22], axis=-1) * 1000
    gates = dict(
        rail_correct=all(bool(hands[side]["rail"]) == expected_rail[side] for side in SIDES),
        hands_strict=all(bool(hands[side]["rail" if expected_rail[side] else "free"]) for side in SIDES),
        feet_correct=all(feet_gates.values()),
        collision_and_seat=physical_pass(geometry),
        body_clear=not intersections and all(bool(result["self_clear"]) for result in hands.values()))
    gates["joint_success"] = all(gates[key] for key in ("rail_correct", "feet_correct", "collision_and_seat", "body_clear"))
    gates["strict_joint_success"] = gates["joint_success"] and gates["hands_strict"]
    return dict(id=sample.name, family=sample.family, hand_action=hand_action, foot_action=foot_action,
                expected_rail=expected_rail, expected_lifts=expected_lifts, hands=hands, geometry=geometry,
                body_intersection_counts=intersections, gates=gates,
                mpjpe_mm=float(errors.mean()), wrists_mm=float(errors[[20, 21]].mean()),
                ankles_mm=float(errors[[7, 8]].mean()))


def summarize(rows):
    buckets = {"all": rows}
    for group in sorted({row["source"] for row in rows}):
        buckets[group] = [row for row in rows if row["source"] == group]
    results = {}
    for group, subset in buckets.items():
        result = {"input_triplets": len(subset), "poses": len({row["id"] for row in subset})}
        for key in ("joints_mm", "wrists_mm", "ankles_mm"):
            result[key] = sum(row[key] for row in subset) / len(subset)
        for key in ("action_matched", "collision", "seat", "physical", "action_and_physical", "action_contact_physical"):
            if key in subset[0]:
                result[key] = sum(row[key] for row in subset)
        result["root_signed_mm"] = float(np.mean([row["root_signed_mm"] for row in subset]))
        if "strict_joint" in subset[0]:
            result["strict_joint"] = sum(row["strict_joint"] for row in subset)
            result["special"] = {key: sum(bool(row["special"]["gates"][key]) for row in subset)
                                 for key in subset[0]["special"]["gates"]}
            hand = {side: defaultdict(int) for side in SIDES}
            for row in subset:
                for side in SIDES:
                    actual = bool(row["special"]["hands"][side]["rail"])
                    expected = bool(row["special"]["expected_rail"][side])
                    hand[side]["rail_positive" if expected else "rail_negative"] += 1
                    hand[side]["rail_hit" if expected else "rail_false_positive"] += actual
                    if row["hand_state"] == "hover" and row.get("hand_side") == side:
                        hand[side]["hover"] += 1
                        hand[side]["hover_false_positive"] += actual
            result["hands"] = dict(hand)
            result["appearance"] = {style: {"count": len(variants), "strict_joint": sum(x["strict_joint"] for x in variants)}
                                    for style in sorted({row["appearance"] for row in subset})
                                    if (variants := [row for row in subset if row["appearance"] == style])}
        results[group] = result
    return results


@dataclass(frozen=True)
class EvaluationContext:
    body: object
    hand_measure: object
    regions: dict
    body_faces: dict


def make_context(body, regions):
    return EvaluationContext(body, HandGeometry(body.faces, body.weights.detach().cpu().numpy(), regions),
                             regions, face_regions(body))


def evaluate_split(model, context, items, assets, palm_ids, *, split):
    model.eval()
    rows = []
    strict = split in ("old_armchair", "new_train", "new_validation", "new_test")
    for item in items:
        sample = item["row"]
        asset = assets[sample.furniture]
        images = item["images"][None].float() / 127.5 - 1.0
        camera = item["camera"][None]
        evidence = {name: value[None] for name, value in item["evidence"].items()}
        boxes, box_mask, supports = contact_geometry_inputs(asset, 1, images.device)
        with torch.inference_mode():
            raw, _ = model(images, camera, boxes, box_mask, supports, evidence=evidence)
            if tuple(raw.shape) != (1, 69) or not bool(torch.isfinite(raw).all()):
                raise ValueError(f"Invalid 69 pose parameters for {sample.name}")
            q, t = parameters(raw, model.checkpoint_stats())
            vertices, joints = context.body(q[0], t[0])
        vertices_np = vertices.detach().cpu().numpy()
        joints_np = joints.detach().cpu().numpy()
        reference = item["joints"]
        err = (joints[:22] - reference[:22]).norm(dim=-1) * 1000.0
        geometry, collision, seat, feet = physics(vertices_np, context.body, asset)
        matched = action_pass(joints, reference)
        contact = mesh_contact_agreement(vertices_np, item["mesh"], palm_ids[sample.furniture], item["surface"],
                                         asset, sample.rail_contact, geometry)
        kind = category(asset, sample)
        row = dict(
            uid=sample.uid, id=sample.name, source=kind, family=sample.family, action=sample.action,
            appearance=sample.appearance, cameras=list(sample.camera_ids), action_matched=matched,
            collision=collision, seat=seat, physical=collision and seat,
            action_and_physical=matched and collision and seat,
            action_contact_physical=matched and collision and seat and contact["contact"],
            contact_checks=contact, joints_mm=float(err.mean()), wrists_mm=float(err[[20, 21]].mean()),
            ankles_mm=float(err[[7, 8]].mean()),
            root_signed_mm=float((joints[0, 2] - reference[0, 2]) * 1000.0),
            root_seat_mm=float((joints[0, 2] - asset["seat_contact"]["z"]) * 1000.0),
            floor_penetration_mm=geometry["ground_penetration_mm"], seat_gap_mm=geometry["seat_gap_mm"],
            feet_gap_mm=feet, furniture_intersections=geometry["intersecting_triangles_by_component"],
            postfit=False)
        if strict:
            special = strict_score(sample, vertices_np, joints_np, context.body, context.hand_measure,
                                   context.regions, context.body_faces, asset, reference.numpy())
            row.update(special=special, hand_state=sample.hand_state, lift_side=sample.lift_side,
                       hand_side=sample.hand_side)
            intended = {"rail" if rail else "thigh" if thigh else "free"
                        for rail, thigh in zip(sample.rail_contact, sample.thigh_contact, strict=True)}
            hands_ok = all(bool(special["hands"][side][state]) for side, state in zip(
                SIDES, ("rail" if rail else "thigh" if thigh else "free"
                        for rail, thigh in zip(sample.rail_contact, sample.thigh_contact, strict=True))))
            row["hands_annotated"] = sorted(intended)
            row["strict_joint"] = bool(matched and hands_ok and special["gates"]["joint_success"])
        rows.append(row)
    return dict(rows=rows, summary=summarize(rows), postfit=False)


def hand_labels(datasets):
    return {row.id: {"rail_contact": list(row.rail_contact), "thigh_contact": list(row.thigh_contact)}
            for row in datasets["new_validation"]}


def hand_counts(report, labels):
    result = {key: dict(n=0, exact=0, full=0) for key in ("rail", "thigh", "hover")}
    for row in report["rows"]:
        label = labels[row["id"]]
        bank = result[row["hand_state"]]
        required = ["rail" if rail else "thigh" if thigh else "free"
                    for rail, thigh in zip(label["rail_contact"], label["thigh_contact"], strict=True)]
        got = row["special"]["hands"]
        bank["n"] += 1
        bank["exact"] += all(got[side][need] for side, need in zip(("left", "right"), required, strict=True))
        bank["full"] += row["strict_joint"]
    result["body_clear"] = sum(row["special"]["gates"]["body_clear"] for row in report["rows"])
    return result


def _finite(value, context):
    result = float(value)
    if not isfinite(result):
        raise ValueError(f"Non-finite development output at {context}")
    return result


def _roster(reports):
    if set(reports) != set(DEV):
        raise ValueError("The guard receives only old and new development results")
    indexed = {}
    for split in DEV:
        data = reports[split]["rows"]
        by_uid = {row["uid"]: row for row in data}
        if len(data) != SIZES[split] or len(by_uid) != len(data):
            raise ValueError(f"Unexpected or duplicated {split} development identities")
        indexed[split] = by_uid
    if set(indexed["old_validation"]) & set(indexed["new_validation"]):
        raise ValueError("The development splits overlap")
    return indexed


def _identity(row, split):
    keys = ["id", "family", "source", "action", "appearance", "cameras"]
    if split == "new_validation":
        keys.extend(("hand_state", "hand_side", "lift_side"))
    result = {key: row[key] for key in keys}
    result["cameras"] = list(result["cameras"])
    if len(result["cameras"]) != 3 or len(set(result["cameras"])) != 3:
        raise ValueError(f"Invalid fixed camera triplet for {row['uid']}")
    return result


def _freeze_pairs(new_validation):
    plain = [row for row in new_validation.values() if row["appearance"] == "plain"]
    families = {row["family"] for row in plain}
    hand_states = {row["hand_state"] for row in plain}
    if len(plain) != 36 or len(families) != 4 or hand_states != {"rail", "hover", "thigh"}:
        raise ValueError("Expected four independent development families and 36 plain cases")
    by_group = {(row["family"], row["hand_state"], row["lift_side"]): row for row in plain}
    expected = {(family, hand, side) for family in families for hand in hand_states for side in (None, *SIDES)}
    if len(by_group) != len(plain) or set(by_group) != expected:
        raise ValueError("Each family and hand state must have one planted and two lifted cases")
    pairs = []
    for family in sorted(families):
        for hand in sorted(hand_states):
            base = by_group[family, hand, None]
            for side in SIDES:
                lifted = by_group[family, hand, side]
                if base["cameras"] != lifted["cameras"] or base["hand_side"] != lifted["hand_side"]:
                    raise ValueError(f"Camera triplet or annotated hand changed in {lifted['uid']}")
                pairs.append(dict(family=family, hand_state=hand, side=side,
                                  base_uid=base["uid"], lifted_uid=lifted["uid"]))
    return pairs


def make_lower_guard_reference(datasets, assets):
    rows = {}
    for split in DEV:
        rows[split] = {}
        for sample in datasets[split]:
            row = {"uid": sample.uid, "id": sample.name, "family": sample.family,
                   "source": category(assets[sample.furniture], sample),
                   "action": sample.action, "appearance": sample.appearance,
                   "cameras": list(sample.camera_ids)}
            if split == "new_validation":
                row.update(hand_state=sample.hand_state, hand_side=sample.hand_side, lift_side=sample.lift_side)
            rows[split][sample.uid] = row
    pairs = _freeze_pairs(rows["new_validation"])
    return dict(
        version="actual_development_stability_v1",
        permitted_checkpoint_steps=list(CHECKPOINT_STEPS),
        thresholds=dict(old_floor=115, new_floor=40, lift_response=24, support_drift=15,
                        support_grounded=16, both_physical=14, pair_joint=10),
        pairs=pairs,
        roster={split: {uid: _identity(row, split) for uid, row in sorted(rows[split].items())}
                for split in DEV})


def _foot_gaps(row, side):
    gaps = row["special"]["geometry"]["feet_gap_mm"][side]
    return [_finite(gaps[part], f"{row['uid']}/{side}/{part}") for part in STATIONS]


def _grounded(gaps):
    return all(-FLOOR_TOLERANCE_MM <= gap <= SUPPORT_GAP_MAX_MM for gap in gaps)


def _evaluate_pair(pair, rows):
    before, after = [rows[pair[key]] for key in ("base_uid", "lifted_uid")]
    side = pair["side"]
    support = SIDES[1 - SIDES.index(side)]
    before_lift, after_lift = [_foot_gaps(row, side) for row in (before, after)]
    before_support, after_support = [_foot_gaps(row, support) for row in (before, after)]
    delta = min(after_lift) - min(before_lift)
    drift = max(abs(a - b) for a, b in zip(before_support, after_support, strict=True))
    support_grounded = all(_grounded(values) for values in (before_lift, before_support, after_support))
    both_physical = bool(before["physical"] and after["physical"])
    checks = dict(lift_response=delta >= MIN_LIFT_MM, support_drift=drift <= MAX_SUPPORT_DRIFT_MM,
                  support_grounded=support_grounded, both_physical=both_physical)
    checks["pair_joint"] = all(checks.values())
    return dict(**pair, **checks, lift_change_mm=delta, support_drift_mm=drift,
                lifted_absolute_15mm=min(after_lift) >= MIN_LIFT_MM,
                base_foot_gap_mm=before_lift, lifted_foot_gap_mm=after_lift,
                base_support_gap_mm=before_support, lifted_support_gap_mm=after_support,
                both_seat=bool(before["seat"] and after["seat"]),
                both_floor=all(_finite(row["floor_penetration_mm"], row["uid"]) <= FLOOR_TOLERANCE_MM
                               for row in (before, after)))


def _split_counts(rows, split):
    values = list(rows.values())
    by_source = {}
    for row in values:
        bucket = by_source.setdefault(row["source"], Counter(n=0, floor_clear=0, seat=0))
        bucket["n"] += 1
        bucket["floor_clear"] += _finite(row["floor_penetration_mm"], row["uid"]) <= FLOOR_TOLERANCE_MM
        bucket["seat"] += bool(row["seat"])
    exact = "strict_joint" if split == "new_validation" else "action_contact_physical"
    return dict(n=len(values), floor_clear=sum(v["floor_clear"] for v in by_source.values()),
                joint=sum(bool(row[exact]) for row in values),
                physical=sum(bool(row["physical"]) for row in values),
                joints_mm=mean(_finite(row["joints_mm"], row["uid"]) for row in values),
                by_source={key: dict(value) for key, value in by_source.items()})


def _measures(indexed, pairs):
    splits = {split: _split_counts(indexed[split], split) for split in DEV}
    paired = [_evaluate_pair(pair, indexed["new_validation"]) for pair in pairs]
    pair_counts = {gate: sum(row[gate] for row in paired) for gate in PAIR_GATES}
    counts = dict(**splits, paired=dict(n=len(paired), **pair_counts,
                                        median_lift_change_mm=median(row["lift_change_mm"] for row in paired),
                                        median_support_drift_mm=median(row["support_drift_mm"] for row in paired)))
    return counts, paired


def guard(reports, reference):
    if reference["version"] != "actual_development_stability_v1":
        raise ValueError("Unsupported stability guard contract")
    data = _roster(reports)
    for split in DEV:
        expected = reference["roster"][split]
        if set(data[split]) != set(expected):
            raise ValueError(f"Development case identity drift in {split}")
        for uid, row in data[split].items():
            if _identity(row, split) != expected[uid]:
                raise ValueError(f"Development metadata changed for {uid}")
    counts, pairs = _measures(data, reference["pairs"])
    old, new, paired = [counts[name] for name in (*DEV, "paired")]
    observed = dict(old_floor=old["floor_clear"], new_floor=new["floor_clear"],
                    **{name: paired[name] for name in PAIR_GATES})
    checks = {key: observed[key] >= limit for key, limit in reference["thresholds"].items()}
    passed = all(checks.values())
    rank = [int(passed), old["joint"] + new["joint"], new["joint"], paired["pair_joint"],
            old["floor_clear"] + new["floor_clear"], -old["joints_mm"] - new["joints_mm"]]
    return dict(passed=passed, checks=checks, counts=counts, observed=observed,
                thresholds=dict(reference["thresholds"]), rank=rank, pair_rows=pairs)


def dev_score(reports, protocol):
    result = guard(reports, protocol["lower_guard"])
    hands = hand_counts(reports["new_validation"], hand_labels_from_protocol(protocol))
    initial = protocol["hand_guard"]
    checks = dict(lower=result["passed"], body_clear=hands["body_clear"] >= initial["body_clear"],
                  **{state: hands[state]["exact"] >= initial[state]["exact"] for state in ("rail", "thigh", "hover")})
    rank = [sum(hands[state]["exact"] for state in ("rail", "thigh", "hover")),
            reports["new_validation"]["summary"]["all"]["strict_joint"],
            hands["body_clear"], *result["rank"][1:]]
    return dict(passed=all(checks.values()), checks=checks, hands=hands, lower=result, rank=rank)


def hand_labels_from_protocol(protocol):
    return protocol["hand_labels"]


def make_protocol_guard(datasets, assets):
    return {
        "lower_guard": make_lower_guard_reference(datasets, assets),
        "hand_guard": {
            "rail": {"n": 16, "exact": 7, "full": 1},
            "thigh": {"n": 16, "exact": 1, "full": 0},
            "hover": {"n": 16, "exact": 16, "full": 12},
            "body_clear": 32,
        },
        "hand_labels": hand_labels(datasets),
    }
