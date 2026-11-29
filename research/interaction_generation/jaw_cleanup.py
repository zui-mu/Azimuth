"""Bounded local jaw opening with the frozen, complete geometry certificate."""

import numpy as np

from .geometry import SURFACE_EPS_M


_HEAD, _JAW = 15, 22
_ORAL_LABELS = {(_HEAD, _JAW), (_JAW, _JAW)}
_EYEBALL_LABELS = {(_HEAD, 23), (_HEAD, 24)}
_EYEBALL_BUCKETS = {"eyeball_shell": "eyeball_shell_pairs",
                    "migrated_intrinsic_eye": "migrated_intrinsic_pairs"}
_OPENING_DEGREES = (.5, 1., 1.5, 2., 2.5, 3.)
_RANK = {"fail": 0, "uncertain": 1, "pass": 2}
_CAD_PAIRS = ("surface_pairs", "transverse_pairs")
_CONTAINMENT = ("inside_body_ids", "inside_cad_ids")
_SELF_PAIRS = ("new_pairs", "resting_pairs_present", "migrated_intrinsic_pairs",
               "eyeball_shell_pairs", "adjacent_joint_fold_pairs",
               "intrinsic_toe_pairs", "thigh_touch_pairs")
_EDGE_KEYS = ("body_part", "surface", "role")


def _blocking(report):
    ledger = report["self_intersection"]
    pairs = set(map(tuple, ledger["new_pairs"]))
    if ledger["status"] == "not_checked" or len(pairs) != ledger["new_pair_count"]:
        return None
    return pairs


def _face_groups(pairs, face_labels):
    return {p: tuple(sorted((face_labels[p[0]], face_labels[p[1]]))) for p in pairs}


def _raw_pairs(report):
    ledger = report["self_intersection"]
    return set().union(*(map(tuple, ledger.get(key, ())) for key in _SELF_PAIRS))


def _no_cad_regression(before, after):
    return (_RANK[after["status"]] >= _RANK[before["status"]]
            and all(set(map(tuple, after[key])) <= set(map(tuple, before[key])) for key in _CAD_PAIRS)
            and all(set(after[key]) <= set(before[key]) for key in _CONTAINMENT))


def _no_contact_regression(before, after, contacts):
    if len(before) != len(after) or len(before) != len(contacts):
        return False
    for original, candidate, declared in zip(before, after, contacts, strict=True):
        if (any(original[key] != declared[key] or candidate[key] != declared[key] for key in _EDGE_KEYS)
                or _RANK[candidate["status"]] < _RANK[original["status"]]
                or (declared["role"] != "clearance" and candidate["close_count"] < original["close_count"])):
            return False
    return True


def _regressions(before, after, contacts, raw, blocking, initial_active, face_labels):
    reasons = []
    ocular = {}
    pairs = _blocking(after)
    if pairs is None:
        return ["incomplete_candidate_self_certificate"], ocular
    current_raw = _raw_pairs(after)
    if (initial_active & current_raw
            or (_HEAD, _JAW) in _face_groups(pairs, face_labels).values()):
        reasons.append("head_jaw_still_intersecting")
    novel_other = _face_groups(current_raw - raw, face_labels)
    eligible_eyes = {pair for pair, label in novel_other.items()
                     if label in _EYEBALL_LABELS and pair not in pairs}
    allowed_eyeballs = set()
    for group, bucket in _EYEBALL_BUCKETS.items():
        classified = eligible_eyes & set(map(tuple, after["self_intersection"].get(bucket, ())))
        allowed_eyeballs.update(classified)
        ocular[f"allowed_new_{group}_pair_count"] = len(classified)
        ocular[f"allowed_new_{group}_pairs"] = sorted(map(list, classified))
    if not pairs <= blocking or any(label not in _ORAL_LABELS and pair not in allowed_eyeballs
                                    for pair, label in novel_other.items()):
        reasons.append("new_self_pair")
    if not _no_cad_regression(before["cad"], after["cad"]):
        reasons.append("cad_or_containment")
    prior_ground_depth = max(0., -before["ground_min_mm"])
    if -after["ground_min_mm"] > max(prior_ground_depth, 1000. * SURFACE_EPS_M):
        reasons.append("ground")
    if not _no_contact_regression(before["contacts"], after["contacts"], contacts):
        reasons.append("contact")
    old_support, new_support = before["support"], after["support"]
    if (_RANK[new_support["status"]] < _RANK[old_support["status"]]
            or not set(new_support["missing_support_groups"]) <= set(old_support["missing_support_groups"])):
        reasons.append("support")
    old_natural, new_natural = before["naturalness"], after["naturalness"]
    if (_RANK[new_natural["status"]] < _RANK[old_natural["status"]]
            or not set(new_natural["violations"]) <= set(old_natural["violations"])):
        reasons.append("naturalness")
    return reasons, ocular


def clean(body, verifier, cad, q, t, contacts, report):
    """Try a small positive jaw opening when a blocking head×jaw pair is certified.

    Use an exhaustive frozen verifier report for q/t. The first candidate with
    no head×jaw blockers, no new blockers and no regression of other constraints
    is returned. A local success can still leave the overall pose ineligible.
    """
    if verifier.body is not body:
        raise ValueError("Jaw cleanup requires the verifier for this same body.")
    pose = np.asarray(q)
    if pose.shape != (55, 3) or not np.isfinite(pose).all() or pose.dtype.kind != "f":
        raise ValueError("Expected finite 55×3 floating SMPL-X native rotations.")
    trace = dict(applied=False, reason="incomplete_self_certificate", attempts=[],
                 allowed_new_eyeball_shell_pair_count=0, allowed_new_eyeball_shell_pairs=[],
                 allowed_new_migrated_intrinsic_eye_pair_count=0, allowed_new_migrated_intrinsic_eye_pairs=[])
    blocking = _blocking(report)
    if blocking is None:
        return q, report, trace
    labels = verifier.face_labels
    head_jaw = {p for p, group in _face_groups(blocking, labels).items() if group == (_HEAD, _JAW)}
    trace.update(reason="no_blocking_head_jaw", initial_head_jaw_pairs=len(head_jaw),
                 final_head_jaw_pairs=len(head_jaw))
    if not head_jaw:
        return q, report, trace
    limit = np.deg2rad(_OPENING_DEGREES[-1])
    initial = float(pose[_JAW, 0])
    if not 0. <= initial < limit:
        trace["reason"] = "jaw_x_outside_search"
        return q, report, trace
    raw = _raw_pairs(report)
    for degrees in _OPENING_DEGREES:
        angle = np.asarray(np.deg2rad(degrees), dtype=pose.dtype)
        if angle.item() > limit:
            angle = np.nextafter(angle, np.asarray(0., dtype=pose.dtype))
        if angle.item() <= initial:
            continue
        candidate = pose.copy()
        candidate[_JAW, 0] = angle
        exact = verifier.evaluate(candidate, t, cad, contacts)
        reasons, ocular = _regressions(report, exact, contacts, raw, blocking, head_jaw, labels)
        trace["attempts"].append(dict(jaw_x_deg=degrees, rejected_by=reasons,
                                      exact_status=exact["status"], **ocular))
        if not reasons:
            trace.update(applied=True, reason="head_jaw_cleared", final_head_jaw_pairs=0,
                         selected_jaw_x_deg=float(np.rad2deg(float(angle))),
                         delta_jaw_x_deg=float(np.rad2deg(float(angle) - initial)),
                         **ocular)
            return candidate, exact, trace
    trace["reason"] = "bounded_opening_rejected"
    return q, report, trace
