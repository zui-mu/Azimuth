"""An optional, bounded CAD step after a frozen Unified v1 prediction."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from time import perf_counter

import numpy as np
import torch

from azimuth.core.collision import TRIANGLE_TOLERANCE_M, assess_mesh
from azimuth.prediction.unified import axis_angle_to_matrix, contact_geometry_inputs, pack_pose, validate_cad
from azimuth.solver.policy import LEGACY, resolve_policy

from .lower_refiner import plantar_quality
from .visual_fidelity import visual_fidelity, visual_score


LOWER_JOINTS = {1, 2, 4, 5, 7, 8, 10, 11}
ARMS = ((16, 18, 20), (17, 19, 21))
TOL_MM = 1000. * TRIANGLE_TOLERANCE_M
SEAT_CAP_MM = 5.
SIDES = ("left", "right")


@dataclass(frozen=True)
class Limits:
    degrees: float
    wrist_mm: float
    root_mm: float


SMALL = Limits(15., 15., 2.)
LARGE = Limits(55., 125., 100.)


def limits_for_lower_policy(policy, lower_trace):
    """Keep SMALL/LARGE unchanged; medium seat recovery requires its explicit flag."""
    mode = (lower_trace or {}).get("mode", "small")
    if mode == "seated_root_and_legs":
        return LARGE
    if (mode == "seat_aware_recovery" and policy is not None
            and getattr(policy, "seat_recovery_mode", False)):
        return Limits(SMALL.degrees, SMALL.wrist_mm, float(policy.seat_recovery_root_mm))
    return SMALL


def _copy_prediction(result):
    # Return normal tensors with storage independent of the v1 result.
    with torch.inference_mode(False):
        return {**result, **{name: result[name].clone()
                            for name in ('pose', 'translation', 'packed', 'vertices', 'joints')}}


def joint_changes_deg(before, after):
    """Geodesic local rotation change, with exact zero for untouched rows."""
    previous = axis_angle_to_matrix(before.double())
    current = axis_angle_to_matrix(after.double())
    relative = previous.transpose(-1, -2) @ current
    cosine = ((relative.diagonal(dim1=-1, dim2=-2).sum(-1) - 1.) / 2.).clamp(-1., 1.)
    degrees = torch.rad2deg(cosine.acos())
    return torch.where((before == after).all(-1), 0., degrees)


def rigid_step_error(translation_delta, model_to_chair):
    delta = model_to_chair @ translation_delta
    return float(delta[:2].norm() * 1000.), float(delta[2] * 1000.)


def locked_joint_ids(route):
    mutable = LOWER_JOINTS | {joint for arm, state in zip(ARMS, route, strict=True)
                              if state in (0, 1) for joint in arm}
    return sorted(set(range(55)) - mutable)


def trace_motion(before, after, body):
    degrees = joint_changes_deg(before['pose'], after['pose'])
    horizontal, vertical = rigid_step_error(after['translation'] - before['translation'],
                                            body.model_to_chair)
    movement = (after['joints'] - before['joints']).norm(dim=-1) * 1000.
    return {
        'root_xy_mm': horizontal, 'root_z_mm': vertical, 'joint_max_deg': float(degrees.max()),
        'joint_median_deg': float(degrees.median()), 'per_joint_deg': degrees.tolist(),
        'wrist_mm': movement[[20, 21]].tolist(), 'elbow_mm': movement[[18, 19]].tolist(),
    }


def physical_metrics(vertices, body, asset):
    return assess_mesh(vertices.numpy(), body.faces, asset, body.template)


def seat_fails(metrics):
    gaps = [gap for gap in metrics['seat_gap_mm'].values() if gap is not None]
    return int(not gaps or not -TOL_MM <= min(gaps) <= SEAT_CAP_MM)


def guard_geometry(previous, candidate):
    """Check non-regression of physical predicates that require no reference pose."""
    prev_counts = previous['intersecting_triangles_by_component']
    post_counts = candidate['intersecting_triangles_by_component']
    if any(count > 0 and not prev_counts.get(component, 0) for component, count in post_counts.items()):
        return 'new_cad_intersection'
    if set(candidate['components_enclosed_by_human_mesh']) - set(previous['components_enclosed_by_human_mesh']):
        return 'new_cad_enclosure'
    if candidate['ground_penetration_mm'] > max(TOL_MM, previous['ground_penetration_mm']) + 1.e-5:
        return 'worsened_ground_penetration'
    if seat_fails(previous) == 0 and seat_fails(candidate) != 0:
        return 'lost_seat_window'
    prev_depth = previous['sampled_penetration_mm_by_component']
    post_depth = candidate['sampled_penetration_mm_by_component']
    if any(depth > max(TOL_MM, prev_depth.get(component, 0.)) + 1.e-5
           for component, depth in post_depth.items()):
        return 'worsened_cad_containment'
    return None


def guard_arms(previous, candidate, *, policy=None):
    if not previous or not candidate:
        return None
    semantic = bool(policy is not None and getattr(policy, "semantic_contact", False))
    for side, old in previous['hands'].items():
        new = candidate['hands'][side]
        if old['state'] == 'free':
            # For a free-state hand the hand_stats "contact" field is free validity
            # (no rail/thigh contact and clearance satisfied). Losing it is the conflict.
            if old.get('contact') and not new.get('contact'):
                return 'created_free_hand_contact'
        else:
            if semantic:
                if old.get('semantic_contact') and not new.get('semantic_contact'):
                    return 'lost_observed_hand_contact'
            elif old['contact_legacy'] and not new['contact_legacy']:
                return 'lost_observed_hand_contact'
        if any(count > old['self_triangle_pairs'].get(name, 0)
               for name, count in new['self_triangle_pairs'].items()):
            return 'worsened_body_self_intersection'
    return None


def _feet_floor_m(geometry):
    feet = geometry.get('feet_gap_mm', {}) if geometry else {}
    rows = []
    for side in SIDES:
        part = feet.get(side, {}) or {}
        values = []
        for key in ('heel', 'forefoot'):
            raw = part.get(key)
            if raw is None or not np.isfinite(float(raw)):
                values.append(1.0)
            else:
                values.append(float(raw) / 1000.0)
        rows.append(values)
    return torch.tensor(rows, dtype=torch.float32)


def plantar_summary(geometry, lift, planted, known, intent_details=None):
    floor = _feet_floor_m(geometry)
    quality = plantar_quality(floor, lift, planted, known)
    rows = []
    for i, side in enumerate(SIDES):
        lifted = bool(lift[i])
        detail = intent_details[i] if intent_details else {
            "state": "LIFTED" if lifted else ("PLANTED" if bool(planted[i]) else "UNCERTAIN"),
            "evidence_source": "derived"}
        if lifted:
            violation = float(quality['lift_violation_m'][i])
            passed = bool(quality['lift_pass'][i])
        else:
            violation = float(quality['planted_violation_m'][i])
            passed = bool(quality['planted_pass'][i])
        rows.append({
            "side": side,
            "heel_gap_mm": float(quality['heel_gap_m'][i]) * 1000.0,
            "forefoot_gap_mm": float(quality['forefoot_gap_m'][i]) * 1000.0,
            "min_gap_mm": float(quality['min_gap_m'][i]) * 1000.0,
            "max_gap_mm": float(quality['max_gap_m'][i]) * 1000.0,
            "tilt_gap_mm": float(quality['tilt_gap_m'][i]) * 1000.0,
            "ground_penetration_mm": float(quality['ground_penetration_m'][i]) * 1000.0,
            "intended_state": detail.get("state", quality['intent_status'][i]),
            "evidence_source": detail.get("evidence_source", "derived"),
            "support_violation_mm": violation * 1000.0,
            "support_status": "PASS" if passed else "FAIL",
        })
    return {"sides": rows}


def _hand_rank_metrics(upper):
    if not upper or not upper.get('hands'):
        return {"missing": 0, "free_conflicts": 0, "lost_contact": 0, "unexpected_free": 0,
                "residual_mm": 0.0, "self_pairs": 0, "failed_hands": 0}
    hands = upper['hands']
    missing = sum(1 for hand in hands.values() if hand['state'] != 'free' and not hand['contact'])
    free_conflicts = sum(1 for hand in hands.values() if hand['state'] == 'free' and not hand['contact'])
    residual = sum(float(hand.get('contact_residual_mm', 0.0))
                   for hand in hands.values() if hand['state'] != 'free')
    self_pairs = sum(sum(hand.get('self_triangle_pairs', {}).values()) for hand in hands.values())
    return {"missing": missing, "free_conflicts": free_conflicts, "lost_contact": 0,
            "unexpected_free": free_conflicts, "residual_mm": residual,
            "self_pairs": self_pairs, "failed_hands": missing}


def _hand_rank_metrics_v2(upper, semantic):
    if not upper or not upper.get('hands'):
        return {"missing": 0, "free_conflicts": 0, "lost_contact": 0, "unexpected_free": 0,
                "residual_mm": 0.0, "best_residual_mm": 0.0, "strict_fail": 0,
                "self_pairs": 0, "failed_hands": 0}
    hands = upper['hands']
    contact_key = "semantic_contact" if semantic else "contact"
    missing = sum(1 for hand in hands.values()
                  if hand['state'] != 'free' and not hand.get(contact_key))
    free_conflicts = sum(1 for hand in hands.values()
                         if hand['state'] == 'free' and not hand.get('contact'))
    residual_second = 0.0
    residual_best = 0.0
    strict_fail = 0
    self_pairs = 0
    for hand in hands.values():
        if hand['state'] == 'free':
            continue
        thigh = hand.get('thigh_contact') or {}
        if hand['state'] == 'thigh':
            residual_best += float(thigh.get('contact_residual_mm', hand.get('contact_residual_mm', 0.0)))
            residual_second += float(thigh.get('secondary_support_residual_mm',
                                               hand.get('contact_residual_mm', 0.0)))
            if not thigh.get('strict_two_patch_support', False):
                strict_fail += 1
        else:
            residual_best += float(hand.get('contact_residual_mm', 0.0))
            residual_second += float(hand.get('contact_residual_mm', 0.0))
        self_pairs += sum(int(value) for value in hand.get('self_triangle_pairs', {}).values())
    return {"missing": missing, "free_conflicts": free_conflicts, "lost_contact": 0,
            "unexpected_free": free_conflicts, "residual_mm": residual_second,
            "best_residual_mm": residual_best, "strict_fail": strict_fail,
            "self_pairs": self_pairs, "failed_hands": missing}


def candidate_rank_v2(geometry, upper, motion, *, visual_wrist_mm=0.0, plantar=None,
                      visual=None, policy=None, plantar_baseline=None):
    policy = LEGACY if policy is None else resolve_policy(policy)
    triangles = sum(geometry['intersecting_triangles_by_component'].values())
    containment = sum(depth > TOL_MM for depth in geometry['sampled_penetration_mm_by_component'].values())
    ground = bool(geometry['ground_penetration_mm'] > TOL_MM)
    seat = seat_fails(geometry)
    seat_gaps = [gap for gap in (geometry.get('seat_gap_mm') or {}).values() if gap is not None]
    if not seat_gaps:
        seat_violation = 1.e6
    else:
        minimum_seat = min(float(gap) for gap in seat_gaps)
        seat_violation = max(-TOL_MM - minimum_seat, 0.0, minimum_seat - SEAT_CAP_MM)
    cad_depth = max((geometry.get('sampled_penetration_mm_by_component') or {}).values(), default=0.0)
    hand_info = _hand_rank_metrics_v2(upper, policy.semantic_contact)
    foot = _foot_rank_terms(plantar)
    lifted_change = 0.0
    if plantar and isinstance(plantar_baseline, dict):
        base_rows = {row.get('side'): row for row in plantar_baseline.get('sides', [])}
        for row in plantar.get('sides', []):
            if row.get('intended_state') == 'LIFTED':
                base = base_rows.get(row.get('side'))
                if base and base.get('min_gap_mm') is not None and row.get('min_gap_mm') is not None:
                    lifted_change += abs(float(row['min_gap_mm']) - float(base['min_gap_mm']))
    fail_ground = int(ground)
    fail_cad = int(triangles > 0 or containment > 0)
    fail_seat = int(seat > 0)
    visual_px = visual_score(visual) if (policy.visual_fidelity and visual) else 0.0
    geometry_failure_count = fail_ground + fail_cad + fail_seat + int(hand_info['self_pairs'] > 0)
    detail = {
        "geometry_failure_count": geometry_failure_count,
        "ground_penetration_mm": float(geometry['ground_penetration_mm']),
        "cad_intersection_count": int(triangles),
        "cad_penetration_mm": float(cad_depth),
        "seat_violation_mm": float(seat_violation),
        "lost_contact_count": int(hand_info['lost_contact']),
        "unexpected_free_hand_contact_count": int(hand_info['free_conflicts']),
        "failed_hand_count": int(hand_info['failed_hands']),
        "hand_contact_residual_mm": float(hand_info['best_residual_mm']),
        "secondary_hand_support_residual_mm": float(hand_info['residual_mm']),
        "strict_two_patch_fail_count": int(hand_info['strict_fail']),
        "self_intersection_count": int(hand_info['self_pairs']),
        "failed_planted_foot_count": int(foot['failed_planted']),
        "failed_lifted_foot_count": int(foot['failed_lifted']),
        "plantar_violation_mm": float(foot['planted_violation_mm']),
        "lift_violation_mm": float(foot['lift_violation_mm']),
        "lifted_height_change_mm": float(lifted_change),
        "visual_reprojection_error": float(visual_px),
        "visual_wrist_error_mm": float(visual_wrist_mm),
        "root_xy_mm": float(motion['root_xy_mm']),
        "root_z_mm": float(motion['root_z_mm']),
        "root_z_abs_mm": abs(float(motion['root_z_mm'])),
        "joint_max_deg": float(motion['joint_max_deg']),
        "joint_median_deg": float(motion['joint_median_deg']),
        "wrist_delta_mm": float(max(motion['wrist_mm'])),
        "elbow_delta_mm": float(max(motion['elbow_mm'])),
        "seat_violation_raw": float(seat_violation),
    }
    layer_environment = (fail_ground + fail_cad + fail_seat, fail_ground, fail_cad, fail_seat,
                         float(geometry['ground_penetration_mm']) if fail_ground else 0.0)
    layer_intent = (hand_info['free_conflicts'], foot['failed_lifted'],
                    foot['lift_violation_mm'])
    layer_contact = (hand_info['failed_hands'], int(foot['failed_planted']))
    layer_quality = (float(hand_info['best_residual_mm']), float(hand_info['residual_mm']),
                     float(visual_wrist_mm), int(hand_info['self_pairs']),
                     float(cad_depth), float(seat_violation),
                     float(foot['planted_violation_mm']), float(foot['tilt_mm']),
                     float(lifted_change), int(hand_info['strict_fail']))
    layer_visual_motion = (visual_px, float(motion['root_xy_mm']), abs(float(motion['root_z_mm'])),
                           float(motion['joint_max_deg']), float(motion['joint_median_deg']),
                           float(max(motion['wrist_mm'])), float(max(motion['elbow_mm'])))
    layers = {
        "environment": list(layer_environment),
        "intent_semantics": list(layer_intent),
        "required_contact": list(layer_contact),
        "contact_quality_and_risk": list(layer_quality),
        "visual_and_motion": list(layer_visual_motion),
    }
    detail["layers"] = layers
    detail["selection_layers"] = (
        "environment>intent_semantics>required_contact>contact_quality_and_risk>visual_and_motion")
    return (layer_environment, layer_intent, layer_contact, layer_quality, layer_visual_motion), detail


def candidate_rank(geometry, upper, motion, *, visual_wrist_mm=0., policy=None, plantar=None, visual=None,
                   plantar_baseline=None):
    policy = LEGACY if policy is None else resolve_policy(policy)
    if policy.rank_v2:
        rank, _ = candidate_rank_v2(
            geometry, upper, motion, visual_wrist_mm=visual_wrist_mm, plantar=plantar,
            visual=visual, policy=policy, plantar_baseline=plantar_baseline)
        return rank
    triangles = sum(geometry['intersecting_triangles_by_component'].values())
    containment = sum(depth > TOL_MM for depth in geometry['sampled_penetration_mm_by_component'].values())
    ground = geometry['ground_penetration_mm'] > TOL_MM
    seat = seat_fails(geometry)
    free_conflicts = sum(hand['state'] == 'free' and not hand['contact']
                         for hand in upper['hands'].values()) if upper else 0
    if not policy.joint_candidate_selection and not policy.visual_fidelity:
        # Legacy computation semantics preserved for legacy and upper-only arms.
        contacts = (free_conflicts, *upper['deficit'][:3]) if upper else (0,)
        contact_slack = upper['deficit'][-1] if upper else 0.
        legacy = (int(ground) + int(triangles > 0 or containment > 0) + int(seat > 0),
                  contacts, triangles, geometry['ground_penetration_mm'] if ground else 0.,
                  visual_wrist_mm, contact_slack, motion['joint_max_deg'], sum(motion['wrist_mm']))
        if not policy.dual_plantar:
            return legacy
        foot = _foot_rank_terms(plantar)
        foot_tuple = (foot['failed_planted'], foot['failed_lifted'], foot['planted_violation_mm'],
                      foot['lift_violation_mm'], foot['tilt_mm'])
        return (legacy[:6], foot_tuple, legacy[6:])

    hand_info = _hand_rank_metrics(upper)
    foot = _foot_rank_terms(plantar)
    fail_ground = int(ground)
    fail_cad = int(triangles > 0 or containment > 0)
    fail_seat = int(seat > 0)
    seat_gaps = [gap for gap in (geometry.get('seat_gap_mm') or {}).values() if gap is not None]
    if not seat_gaps:
        seat_violation = 1.e6
    else:
        minimum_seat = min(float(gap) for gap in seat_gaps)
        seat_violation = max(-TOL_MM - minimum_seat, 0.0, minimum_seat - SEAT_CAP_MM)
    cad_depth = max((geometry.get('sampled_penetration_mm_by_component') or {}).values(), default=0.0)
    visual_px = visual_score(visual) if (policy.visual_fidelity and visual) else 0.0
    layer_environment = (fail_ground + fail_cad + fail_seat, fail_ground, fail_cad, fail_seat,
                         float(geometry['ground_penetration_mm']) if fail_ground else 0.0)
    layer_intent = (hand_info['free_conflicts'], foot['failed_lifted'], foot['lift_violation_mm'])
    layer_contact = (hand_info['failed_hands'], foot['failed_planted'], hand_info['residual_mm'],
                     foot['planted_violation_mm'], foot['tilt_mm'], hand_info['self_pairs'])
    layer_residual = (float(geometry['ground_penetration_mm']), float(cad_depth), float(seat_violation))
    layer_visual = (visual_px, visual_wrist_mm)
    layer_motion = (motion['root_xy_mm'], motion['root_z_mm'], motion['joint_max_deg'],
                    motion['joint_median_deg'], max(motion['wrist_mm']), max(motion['elbow_mm']))
    return (layer_environment, layer_intent, layer_contact, layer_residual, layer_visual, layer_motion)


def _foot_rank_terms(plantar):
    rows = (plantar or {}).get('sides', []) if isinstance(plantar, dict) else []
    failed_planted = sum(1 for row in rows
                         if row.get('intended_state') == 'PLANTED' and row.get('support_status') != 'PASS')
    failed_lifted = sum(1 for row in rows
                        if row.get('intended_state') == 'LIFTED' and row.get('support_status') != 'PASS')
    planted_violation = sum(float(row.get('support_violation_mm', 0.0)) for row in rows
                            if row.get('intended_state') == 'PLANTED')
    lift_violation = sum(float(row.get('support_violation_mm', 0.0)) for row in rows
                         if row.get('intended_state') == 'LIFTED')
    tilt = sum(float(row.get('tilt_gap_mm', 0.0)) for row in rows
               if row.get('intended_state') == 'PLANTED')
    return {"failed_planted": failed_planted, "failed_lifted": failed_lifted,
            "planted_violation_mm": planted_violation, "lift_violation_mm": lift_violation,
            "tilt_mm": tilt}


def wrist_cue_error_mm(joints, evidence, route):
    weights = evidence['hand_confidence'][:, 0] * evidence['hand_valid'][:, 0]
    weights = weights * weights.new_tensor([state in (0, 1) for state in route])
    observed = evidence['hand_xyz_m'][:, 0]
    weights = weights.masked_fill(~torch.isfinite(observed).all(-1), 0.)
    error = (joints[[20, 21]] - torch.nan_to_num(observed, posinf=0., neginf=0.)).norm(dim=1)
    return float(1000. * torch.dot(error, weights) / weights.sum().clamp_min(1.e-8))


def already_supported(quality, large, policy=None):
    """Extra palm targets apply to failed contacts, not a sound accepted pose."""
    if quality is None:
        return False
    if policy is not None and getattr(policy, "semantic_contact", False):
        if large:
            return quality.get('all_contacts_clear', False)
        return all(hand['state'] == 'free'
                   or (hand.get('semantic_contact') and hand.get('all_clear'))
                   for hand in quality['hands'].values())
    if large:
        return quality.get('all_contacts_clear', False)
    return all(hand['state'] == 'free' or (hand['contact_legacy'] and hand['all_clear'])
               for hand in quality['hands'].values())


def unsupported_rail_indices(result, asset, evidence, route, raw_geometry):
    """Abstain only when a weak positive conflicts with independent visible palms."""
    rejects = []
    for i, side in enumerate(('left', 'right')):
        if route[i] != 0:
            continue
        detail = result['trace']['gate']['sides'][side]
        p_rail, _, p_free = detail['probabilities']
        if not detail['valid'] or p_rail > .72 or p_free < .25:
            continue
        valid = evidence['hand_valid'][i, 1:]
        confidence = evidence['hand_confidence'][i, 1:]
        position = evidence['hand_xyz_m'][i, 1:, 2]
        relative = 1000. * (position - asset['armrests'][side]['z'])
        seen_above = bool((valid & (confidence >= .45) & torch.isfinite(relative) &
                           (relative >= 18.)).all())
        raw = raw_geometry['hands'][side]
        if seen_above and raw['contact'] and raw['all_clear']:
            rejects.append({'index': i, 'side': side, 'p_rail': p_rail, 'p_free': p_free,
                            'observed_palm_gaps_mm': relative.tolist()})
    return rejects


class GeometryRefiner:
    """Explicit second-stage solver operating on fixed weights."""

    def __init__(self, model):
        self.model = model

    def _materialize(self, pose, translation):
        vertices, joints = self.model.body(pose, translation)
        return dict(pose=pose, translation=translation, vertices=vertices, joints=joints)

    def _large_arm_seed(self, result, pose, translation, asset, evidence, route):
        predicted = result['trace']['diagnostic']['upper']['final_pose'][0]
        initial = pose.clone()
        for arm, state in zip(ARMS, route, strict=True):
            if state in (0, 1):
                initial[list(arm)] = predicted[list(arm)]
        _, _, supports = contact_geometry_inputs(asset, 1, pose.device)
        reposed, _ = self.model.refine_arm_seed(initial[None], translation[None], supports,
                                             evidence, asset, route)
        return reposed[0]

    def _visual(self, bundle, context):
        if not context:
            return {"status": "unavailable", "reason": "no visual context"}
        return visual_fidelity(bundle['joints'], bundle['vertices'], self.model, context)

    @torch.inference_mode()
    def refine(self, result, asset, evidence, *, policy=None, visual_context=None):
        policy = resolve_policy(policy)
        if getattr(policy, "joint_lower_search", False):
            return self._refine_joint(result, asset, evidence, policy=policy,
                                      visual_context=visual_context)
        return self._refine_core(result, asset, evidence, policy=policy,
                                 visual_context=visual_context)

    @torch.inference_mode()
    def _refine_core(self, result, asset, evidence, *, policy=None, visual_context=None,
                     lower_override=None, call_quota=None, branch_prefix="", budgets=None):
        from .lower_refiner import refine_lower, recheck_lower
        from .upper_refiner import ExactBudget, refine_upper, upper_quality

        policy = resolve_policy(policy)
        validate_cad(asset)
        start = perf_counter()
        stage_ms = {'lower_search': 0., 'upper_search': 0., 'exact_review': 0.,
                    'seed_preparation': 0.}
        if budgets is None and policy.shared_upper_budget:
            budgets = {side: ExactBudget(max(policy.upper_exact_budgets)) for side in SIDES}
        quota_start = ({side: budgets[side].unique_exact_candidates for side in SIDES}
                       if budgets is not None and call_quota is not None else None)

        def quota_remaining():
            if quota_start is None:
                return None
            return {side: max(0, int(call_quota) -
                              (budgets[side].unique_exact_candidates - quota_start[side]))
                    for side in SIDES}

        def measured(name, function, *args, **kwargs):
            begun = perf_counter()
            try:
                return function(*args, **kwargs)
            finally:
                stage_ms[name] += 1000. * (perf_counter() - begun)

        baseline = {name: result[name] for name in ('pose', 'translation', 'vertices', 'joints')}
        frozen_route = list(result['trace']['route'])
        use_upper = all(side in asset.get('armrests', {}) for side in ('left', 'right'))
        route = frozen_route if use_upper else [2, 2]
        locked = locked_joint_ids(route)
        model = self.model
        if lower_override is None:
            pose, translation, lower_trace = measured('lower_search', refine_lower, model, result, asset, evidence,
                                                      policy=policy)
        else:
            pose, translation, lower_trace = lower_override
        # Foot intent and dual-plantar masks from the runtime classifier only.
        lift_t = torch.as_tensor(lower_trace.get('protecting_lift', [False, False]), device=result['pose'].device)
        confident_t = torch.as_tensor(lower_trace.get('confident_ground', [False, False]), device=result['pose'].device)
        intent_details = lower_trace.get('foot_intent')
        if not intent_details:
            states = ["LIFTED" if bool(lift_t[i]) else ("PLANTED" if bool(confident_t[i]) else "UNCERTAIN")
                      for i in range(2)]
            intent_details = [{"side": SIDES[i], "state": states[i],
                               "evidence_source": "derived_from_lower_trace",
                               "enough_visual": bool(confident_t[i])} for i in range(2)]
        planted_t = torch.tensor([row.get("state") == "PLANTED" for row in intent_details],
                                 dtype=torch.bool, device=result['pose'].device)
        known_t = torch.tensor([bool(row.get("enough_visual", True)) or row.get("state") == "PLANTED"
                                for row in intent_details], dtype=torch.bool, device=result['pose'].device)
        foot_masks = {"lift": lift_t, "planted": planted_t, "known": known_t, "intent_details": intent_details}
        _, root_step = rigid_step_error(translation - baseline['translation'], model.body.model_to_chair)
        large = lower_trace.get('mode') == 'seated_root_and_legs'
        limits = limits_for_lower_policy(policy, lower_trace)

        def foot_summary(geometry):
            return plantar_summary(geometry, lift_t, planted_t, known_t, intent_details) if policy.dual_plantar else None

        def visual_enabled():
            return bool(policy.visual_fidelity and visual_context)

        if (not use_upper or frozen_route == [2, 2]) and torch.equal(pose, baseline['pose']) \
                and torch.equal(translation, baseline['translation']):
            elapsed = (perf_counter() - start) * 1000.
            base_visual = self._visual(baseline, visual_context) if visual_enabled() else {"status": "disabled"}
            base_plantar = {
                "sides": lower_trace.get("plantar_before", [])
            } if policy.dual_plantar else None
            hand_counts = {}
            for i, side in enumerate(SIDES):
                if route[i] != 2:
                    hand_counts[side] = {
                        "target_state": ("rail", "thigh", "free")[route[i]],
                        "geometry_candidates": 0, "ik_trials": 0, "motion_feasible": 0,
                        "unique_candidates": 0, "exact_checked": 0, "first_feasible_rank": None,
                        "first_accepted_rank": None,
                        "exact_checked_per_branch": {}, "exact_checked_per_side": {side: 0},
                        "exact_checked_total": 0, "unique_exact_candidates": 0,
                        "duplicate_candidates": 0, "budget_exhausted": False,
                        "early_stop_reason": "no_upper_search_needed",
                        "contact_patch_count": 0, "thigh_gap_mm": None, "penetration_mm": 0.0,
                        "self_intersection_count": 0, "strict_two_patch_support": False,
                        "semantic_contact": False, "thigh_contact": None,
                        "applied": False, "rejection_reason": "no_active_upper_search",
                        "exact_search_budget": 0, "rejection_counts": {}, "branches": [],
                    }
            trace = {
                'mode': 'small', 'chosen': 'v1', 'frozen_hand_route': frozen_route,
                'applied_route': frozen_route, 'rail_abstentions_considered': [], 'lower': lower_trace,
                'proposals': [], 'motion': trace_motion(baseline, baseline, model.body),
                'upper_seed': None, 'stage_times_ms': {**stage_ms, 'total': elapsed},
                'elapsed_ms': elapsed, 'limits': limits.__dict__.copy(),
                'root_candidate_z_mm': root_step, 'final_sole_recheck': None,
                'solver_policy': policy.to_dict(), 'inferred_foot_intent': intent_details,
                'plantar_before': base_plantar, 'plantar_after': base_plantar,
                'hand_candidate_counts': hand_counts, 'candidate_ranks': [],
                'exact_search_budget': {'list': list(policy.upper_exact_budgets)
                                        if policy.adaptive_upper_search else [5]},
                'upper_budget': None,
                'selected_candidate_reason': 'lower_and_upper_unchanged',
                'rejection_counts': {}, 'selected_candidate': 'v1',
                'fallback_reason': 'lower_and_upper_unchanged; baseline retained',
                'visual_before': base_visual,
                'visual_after': base_visual if visual_enabled() else {"status": "disabled"},
            }
            return _copy_prediction({**result, 'refiner_trace': trace})
        abstentions = []
        search_upper = use_upper and not getattr(self, "skip_upper", False)
        if search_upper and not large and 0 in route:
            gate = result['trace']['gate']['sides']
            if any(state == 0 and gate[side]['probabilities'][0] <= .72
                   for side, state in zip(('left', 'right'), route, strict=True)):
                original_arms = result['trace']['diagnostic']['upper']['final_pose'][0]
                free_geometry = measured('exact_review', upper_quality, model, original_arms,
                                         baseline['translation'], asset, [2, 2])
                abstentions = unsupported_rail_indices(result, asset, evidence, route, free_geometry)
                if abstentions:
                    route = list(route)
                    pose = pose.clone()
                    for veto in abstentions:
                        i = veto['index']
                        route[i] = 2
                        pose[list(ARMS[i])] = original_arms[list(ARMS[i])]

        def inspect(bundle):
            upper = upper_quality(model, bundle['pose'], bundle['translation'], asset, route,
                                  vertices=bundle['vertices'],
                                  semantic=policy.semantic_contact) if use_upper else None
            physics = upper['physics'] if upper else physical_metrics(bundle['vertices'], model.body, asset)
            return physics, upper

        def rank_bundle(geometry, upper, motion, *, visual_wrist_mm=0.0, plantar=None, visual=None,
                        plantar_baseline=None):
            if policy.rank_v2:
                return candidate_rank_v2(
                    geometry, upper, motion, visual_wrist_mm=visual_wrist_mm, plantar=plantar,
                    visual=visual, policy=policy, plantar_baseline=plantar_baseline)
            return (candidate_rank(geometry, upper, motion, visual_wrist_mm=visual_wrist_mm,
                                   policy=policy, plantar=plantar, visual=visual), None)

        baseline_physics, baseline_upper = measured('exact_review', inspect, baseline)
        before_motion = trace_motion(baseline, baseline, model.body)
        initial_visual = wrist_cue_error_mm(baseline['joints'], evidence, route) if large else 0.
        baseline_visual = self._visual(baseline, visual_context) if visual_enabled() else {"status": "disabled"}
        baseline_plantar_summary = foot_summary(baseline_physics)
        baseline_rank, baseline_rank_detail = rank_bundle(
            baseline_physics, baseline_upper, before_motion, visual_wrist_mm=initial_visual,
            plantar=baseline_plantar_summary, visual=baseline_visual)
        best = (baseline_rank, 'v1', baseline, before_motion, baseline_upper)
        inspected = []
        audited = {'v1': best}
        audit_info = {'v1': {'geometry': baseline_physics, 'upper': baseline_upper,
                             'visual': baseline_visual, 'plantar': baseline_plantar_summary,
                             'motion': before_motion}}
        proposal_rows = {}
        pending = []

        def consider(label, q, t, *, arm_trace=None):
            nonlocal best
            row = {'stage': label}
            if arm_trace is not None:
                row['upper'] = arm_trace
            inspected.append(row)
            proposal_rows[label] = row
            if not torch.isfinite(q).all() or not torch.isfinite(t).all():
                row['rejected'] = 'non_finite'
                return
            if not torch.equal(q[locked], baseline['pose'][locked]):
                row['rejected'] = 'changed_frozen_joints'
                return
            if torch.equal(q, baseline['pose']) and torch.equal(t, baseline['translation']):
                row['rejected'] = 'identical'
                return
            clone = next((i for i in audited.values()
                          if torch.equal(q, i[2]['pose']) and torch.equal(t, i[2]['translation'])), None)
            if clone:
                row['rejected'] = 'already_scored'
                row['equivalent_to'] = clone[1]
                return
            candidate = self._materialize(q, t)
            motion = trace_motion(baseline, candidate, model.body)
            row['motion'] = {k: v for k, v in motion.items() if k != 'per_joint_deg'}
            if (motion['root_xy_mm'] > .002 or abs(motion['root_z_mm']) > limits.root_mm + 1.e-4
                    or motion['joint_max_deg'] > limits.degrees + 1.e-4
                    or max(motion['wrist_mm']) > limits.wrist_mm + 1.e-4):
                row['rejected'] = 'action_fidelity_bound'
                return
            geometry, upper = measured('exact_review', inspect, candidate)
            rejection = guard_geometry(baseline_physics, geometry)
            if rejection:
                row['rejected'] = rejection
                return
            rejection = guard_arms(baseline_upper, upper, policy=policy)
            if rejection:
                base_label = (label[len(branch_prefix):]
                              if branch_prefix and label.startswith(branch_prefix) else label)
                if (rejection == 'lost_observed_hand_contact' and policy.joint_candidate_selection
                        and arm_trace is None and base_label in ('lower', 'lower+rail_abstention')):
                    lost_key = 'semantic_contact' if policy.semantic_contact else 'contact_legacy'
                    lost_sides = [side for side, old in baseline_upper['hands'].items()
                                  if old.get(lost_key) and not upper['hands'][side].get(lost_key)]
                    if lost_sides:
                        row['pending_contact_repair'] = True
                        row['pending_sides'] = lost_sides
                        row['rejected'] = 'pending_contact_repair'
                        row['rejection_reason'] = rejection
                        pending.append((label, q.clone(), t.clone(), row))
                        return
                row['rejected'] = rejection
                return
            visual = self._visual(candidate, visual_context) if visual_enabled() else {"status": "disabled"}
            plantar = foot_summary(geometry)
            visual_mm = wrist_cue_error_mm(candidate['joints'], evidence, route) if large else 0.
            rank, rank_detail = rank_bundle(
                geometry, upper, motion, visual_wrist_mm=visual_mm, plantar=plantar,
                visual=visual, plantar_baseline=baseline_plantar_summary)
            row['rank'] = rank
            if rank_detail is not None:
                row['rank_detail'] = rank_detail
            if policy.dual_plantar:
                row['plantar'] = plantar
            if policy.visual_fidelity:
                row['visual'] = {key: value for key, value in visual.items() if key != 'per_point_px'}
            row['geometry_failures'] = {
                "ground_penetration_mm": geometry['ground_penetration_mm'],
                "cad_intersections": sum(geometry['intersecting_triangles_by_component'].values()),
                "seat_fails": seat_fails(geometry),
            }
            audited[label] = (rank, label, candidate, motion, upper)
            audit_info[label] = {'geometry': geometry, 'upper': upper, 'visual': visual,
                                 'plantar': plantar, 'motion': motion}
            if rank < best[0]:
                best = audited[label]

        lower_label = branch_prefix + ('lower+rail_abstention' if abstentions else 'lower')
        arm_resolve_label = branch_prefix + 'lower+v1_arm_resolve'
        consider(lower_label, pose, translation)
        main_upper_branch = bool(use_upper and any(s in (0, 1) for s in route))
        pending_cap = None
        if policy.staged_budget and budgets and pending:
            branch_count = len(pending) + (1 if main_upper_branch else 0)
            pending_cap = max(12, max(policy.upper_exact_budgets) // max(1, branch_count))
        for pending_label, pending_q, pending_t, pending_row in (list(pending) if search_upper else []):
            cap = pending_cap
            qremain = quota_remaining()
            if call_quota is not None:
                cap_map = {side: (min(cap, qremain[side]) if cap is not None else qremain[side])
                           for side in SIDES}
            else:
                cap_map = cap
            repair_pose, repair_trace = measured(
                'upper_search', refine_upper, model, pending_q, pending_t, asset, evidence, route,
                large=large, anchor_pose=baseline['pose'], anchor_translation=baseline['translation'],
                policy=policy, budgets=budgets, branch=pending_label + '+upper_repair',
                gate_sides=result.get('trace', {}).get('gate', {}).get('sides'),
                branch_cap=cap_map)
            pending_row['repair_attempted'] = True
            finalists_ms = min(sum(side.get('exact_ms', 0.) for side in repair_trace.get('moves', [])),
                               stage_ms['upper_search'])
            stage_ms['upper_search'] -= finalists_ms
            stage_ms['exact_review'] += finalists_ms
            consider(pending_label + '+upper_repair', repair_pose, pending_t, arm_trace=repair_trace)
        chosen_seed = None
        if search_upper and any(s in (0, 1) for s in route):
            if large and not getattr(model, "skip_decoder", False):
                seed = measured('seed_preparation', self._large_arm_seed,
                                result, pose, translation, asset, evidence, route)
                consider(arm_resolve_label, seed, translation)
            seeds = [audited[label] for label in (lower_label, arm_resolve_label) if label in audited]
            selected = min(seeds, key=lambda item: item[0]) if seeds else audited['v1']
            if not large and best[1] != 'v1':
                selected = best
            chosen_seed, selected_model, quality = selected[1], selected[2], selected[4]
            if not already_supported(quality, large, policy=policy):
                cap = quota_remaining() if call_quota is not None else None
                candidate, arm_trace = measured('upper_search', refine_upper, model,
                    selected_model['pose'], selected_model['translation'], asset, evidence, route, large=large,
                    anchor_pose=baseline['pose'], anchor_translation=baseline['translation'],
                    policy=policy, budgets=budgets, branch=chosen_seed + '+upper',
                    gate_sides=result.get('trace', {}).get('gate', {}).get('sides'),
                    branch_cap=cap)
                finalists_ms = sum(side.get('exact_ms', 0.) for side in arm_trace.get('moves', []))
                finalists_ms = min(finalists_ms, stage_ms['upper_search'])
                stage_ms['upper_search'] -= finalists_ms
                stage_ms['exact_review'] += finalists_ms
                consider(chosen_seed + '+upper', candidate, selected_model['translation'], arm_trace=arm_trace)

        tail = None
        if not getattr(model, "skip_lower", False) and ('upper' in best[1] or 'v1_arm_resolve' in best[1]):
            label, chosen = best[1:3]
            final_q, final_t, tail = measured('lower_search', recheck_lower, model, chosen['pose'],
                                            chosen['translation'], asset, evidence, lower_trace, max_root_mm=1.,
                                            policy=policy)
            if not (torch.equal(final_q, chosen['pose']) and torch.equal(final_t, chosen['translation'])):
                _, extra_mm = rigid_step_error(final_t - chosen['translation'], model.body.model_to_chair)
                if abs(extra_mm) <= 1.0001:
                    consider(label + '+sole_recheck', final_q, final_t)
        _, label, chosen, motion, _ = best
        chosen_info = audit_info.get(label, audit_info['v1'])
        chosen_geometry = chosen_info.get('geometry')
        visual_after = chosen_info.get('visual') if policy.visual_fidelity else {"status": "disabled"}
        if policy.visual_fidelity and visual_after is None:
            visual_after = self._visual(chosen, visual_context)
        plantar_after = foot_summary(chosen_geometry) if policy.dual_plantar else None
        if policy.dual_plantar and plantar_after is None:
            plantar_after = foot_summary(physical_metrics(chosen['vertices'], model.body, asset))
        plantar_before = lower_trace.get('plantar_before')
        if plantar_before is not None:
            plantar_before = {"sides": plantar_before}
        elif policy.dual_plantar:
            plantar_before = baseline_plantar_summary
        visual_before = baseline_visual if policy.visual_fidelity else {"status": "disabled"}
        # Upper search diagnostics from the trace attached to the chosen candidate when present.
        chosen_row = proposal_rows.get(label)
        arm_trace = chosen_row.get('upper') if chosen_row else None
        selected_arm_trace = arm_trace if isinstance(arm_trace, dict) else None
        if arm_trace is None:
            arm_trace = next((row.get('upper') for row in reversed(inspected)
                              if isinstance(row.get('upper'), dict)), None)
        branch_moves = defaultdict(list)
        for row in inspected:
            upper_row = row.get('upper')
            if isinstance(upper_row, dict):
                for move in upper_row.get('moves', []):
                    if isinstance(move, dict) and move.get('side') in SIDES:
                        branch_moves[move['side']].append(move)
        chosen_pose_for_trace = best[2]['pose']
        baseline_pose_for_trace = baseline['pose']
        final_upper = chosen_info.get('upper') or baseline_upper
        hand_candidate_counts = {}
        for i, side in enumerate(SIDES):
            if route[i] == 2 and side not in branch_moves:
                free_hand = ((final_upper or {}).get("hands", {}) or {}).get(side, {})
                hand_candidate_counts[side] = {
                    "target_state": "free",
                    "geometry_candidates": 0, "ik_trials": 0, "motion_feasible": 0,
                    "unique_candidates": 0, "exact_checked": 0,
                    "free_hand_protected": True,
                    "free_hand_arm_joints_locked": True,
                    "free_hand_pose_unchanged": bool(torch.equal(
                        chosen_pose_for_trace[list(ARMS[i])], baseline_pose_for_trace[list(ARMS[i])])),
                    "free_hand_collision": bool(
                        not free_hand.get("all_clear", True) or free_hand.get("furniture_triangle_counts")
                        or free_hand.get("self_triangle_pairs") or not free_hand.get("contact", True)),
                    "free_hand_collision_components": dict(free_hand.get("furniture_triangle_counts") or {}),
                    "free_hand_self_pairs": dict(free_hand.get("self_triangle_pairs") or {}),
                    "applied": False, "early_stop_reason": "free_hand_protected",
                    "rejection_reason": None, "rejection_counts": {}, "exact_search_budget": 0,
                    "budget_exhausted": False, "target_surface": None,
                    "obstacle_aware_candidates_generated": 0, "obstacle_aware_checked": 0,
                    "obstacle_aware_accepted": 0, "branches": [],
                }
                continue
            moves = branch_moves.get(side, [])
            last_move = moves[-1] if moves else {}
            selected_moves = []
            if isinstance(selected_arm_trace, dict):
                selected_moves = [m for m in selected_arm_trace.get('moves', [])
                                  if m.get('side') == side]
            selected_move = selected_moves[-1] if selected_moves else {}
            budget_summary = budgets[side].summary() if budgets else None
            per_branch = {}
            for move in moves:
                branch_name = move.get('branch', 'upper')
                per_branch[branch_name] = per_branch.get(branch_name, 0) + int(
                    move.get('exact_checked', move.get('exact_tried', 0)))
            if budget_summary is not None:
                exact_by_branch = budget_summary['exact_checked_per_branch']
                exact_total = int(budget_summary['exact_checked_total'])
                unique_exact = int(budget_summary['unique_exact_candidates'])
                duplicates = int(budget_summary['duplicate_candidates'])
                exact_side = budget_summary['exact_checked_per_side']
                first_feasible = budget_summary.get('first_feasible_rank')
                first_accepted = budget_summary.get('first_accepted_rank')
                budget_exhausted = bool(budget_summary.get('budget_exhausted'))
            else:
                exact_by_branch = per_branch
                exact_total = sum(per_branch.values())
                unique_exact = sum(int(m.get('exact_checked', m.get('exact_tried', 0))) for m in moves)
                duplicates = 0
                exact_side = {side: exact_total}
                first_feasible = next((m.get('first_feasible_rank') for m in moves
                                       if m.get('first_feasible_rank') is not None), None)
                first_accepted = next((m.get('first_accepted_rank') for m in moves
                                       if m.get('first_accepted_rank') is not None), None)
                budget_exhausted = bool(any(m.get('budget_exhausted') for m in moves))
            if first_feasible is None:
                first_feasible = next((m.get('first_feasible_rank') for m in moves
                                       if m.get('first_feasible_rank') is not None), None)
            if first_accepted is None:
                first_accepted = next((m.get('first_accepted_rank') for m in moves
                                       if m.get('first_accepted_rank') is not None), None)
            hand = final_upper['hands'].get(side, {}) if isinstance(final_upper, dict) else {}
            search_source = selected_move or last_move
            applied = bool(selected_move.get('applied', False))
            rejection_reason = search_source.get('rejection_reason')
            if not moves:
                rejection_reason = ("not_run_already_supported"
                                    if hand.get('contact') or hand.get('semantic_contact') else "not_run")
            early_stop_reason = search_source.get('early_stop_reason')
            if early_stop_reason is None and moves:
                early_stop_reason = next((m.get('early_stop_reason') for m in reversed(moves)
                                          if m.get('early_stop_reason')), None)
            stage_budget_log = []
            local_seed_sources = []
            for move in moves:
                branch_name = move.get('branch', 'upper')
                for entry in move.get('stage_budget_log', []) or []:
                    stage_budget_log.append({"branch": branch_name, **entry})
                for entry in move.get('local_seed_sources', []) or []:
                    local_seed_sources.append({"branch": branch_name, **entry})
            hand_candidate_counts[side] = {
                "target_state": ("rail", "thigh", "free")[route[i]],
                "target_contact_state": search_source.get(
                    "target_contact_state", ("rail", "thigh", "free")[route[i]]),
                "target_surface": search_source.get("target_surface"),
                "obstacle_geometry": search_source.get("obstacle_geometry", []),
                "obstacle_geometry_count": int(search_source.get("obstacle_geometry_count", 0) or 0),
                "obstacle_aware_candidates_generated": int(sum(
                    int(m.get("obstacle_aware_candidates_generated", 0) or 0) for m in moves)),
                "obstacle_aware_checked": int(sum(
                    int(m.get("obstacle_aware_checked", 0) or 0) for m in moves)),
                "obstacle_aware_accepted": int(sum(
                    int(m.get("obstacle_aware_accepted", 0) or 0) for m in moves)),
                "obstacle_aware_detail": next(
                    (m.get("obstacle_aware_detail") for m in reversed(moves)
                     if m.get("obstacle_aware_detail")), {}),
                "geometry_candidates": search_source.get("geometry_candidates"),
                "ik_trials": search_source.get("ik_trials"),
                "motion_feasible": search_source.get("motion_feasible"),
                "unique_candidates": search_source.get("unique_candidates"),
                "generated_geometry_candidates_total": int(sum(
                    int(m.get("geometry_candidates", 0) or 0) for m in moves)),
                "ik_trials_total": int(sum(int(m.get("ik_trials", 0) or 0) for m in moves)),
                "motion_feasible_total": int(sum(int(m.get("motion_feasible", 0) or 0) for m in moves)),
                "retained_unique_candidates_total": int(sum(
                    int(m.get("unique_candidates", 0) or 0) for m in moves)),
                "exact_checked": int(unique_exact) if moves else 0,
                "ordinary_exact_checked": int(sum(int(m.get("ordinary_exact_checked", 0) or 0) for m in moves)),
                "local_exact_checked": int(sum(int(m.get("local_exact_checked", 0) or 0) for m in moves)),
                "local_refinement_candidates": int(sum(int(m.get("local_refinement_candidates", 0) or 0) for m in moves)),
                "local_refinement_checked": int(sum(int(m.get("local_refinement_checked", 0) or 0) for m in moves)),
                "ordinary_candidates_consumed": int(sum(int(m.get("ordinary_candidates_consumed", 0) or 0) for m in moves)),
                "local_candidates_consumed": int(sum(int(m.get("local_candidates_consumed", 0) or 0) for m in moves)),
                "duplicate_exact_attempts": int(sum(int(m.get("duplicate_exact_attempts", 0) or 0) for m in moves)),
                "ordinary_duplicate_attempts": int(sum(int(m.get("ordinary_duplicate_attempts", 0) or 0) for m in moves)),
                "local_duplicate_attempts": int(sum(int(m.get("local_duplicate_attempts", 0) or 0) for m in moves)),
                "accepted_via_local": bool(any(m.get("accepted_via_local") for m in moves)),
                "selected_accepted_via_local": bool(selected_move.get("accepted_via_local")),
                "stage_budget_log": stage_budget_log,
                "local_seed_sources": local_seed_sources,
                "first_feasible_rank": first_feasible,
                "first_accepted_rank": first_accepted,
                "exact_checked_per_branch": exact_by_branch,
                "exact_checked_per_side": exact_side,
                "exact_checked_total": int(exact_total),
                "unique_exact_candidates": int(unique_exact),
                "duplicate_candidates": int(duplicates),
                "budget_exhausted": bool(budget_exhausted or search_source.get('budget_exhausted')),
                "early_stop_reason": early_stop_reason,
                "contact_patch_count": int(hand.get("thigh_patches", 0) or 0),
                "thigh_gap_mm": hand.get("thigh_gap_mm"),
                "penetration_mm": float(hand.get("hand_thigh_penetration_mm", 0.0) or 0.0),
                "self_intersection_count": int(sum(hand.get("self_triangle_pairs", {}).values())),
                "strict_two_patch_support": bool(hand.get("strict_two_patch_support", False)),
                "semantic_contact": bool(hand.get("semantic_contact", False)),
                "thigh_contact": hand.get("thigh_contact"),
                "applied": applied,
                "rejection_reason": rejection_reason,
                "exact_search_budget": search_source.get("exact_search_budget", 0),
                "rejection_counts": search_source.get("rejection_counts", {}),
                "branches": [
                    {"branch": m.get("branch"), "applied": bool(m.get("applied")),
                     "exact_checked": int(m.get("exact_checked", m.get("exact_tried", 0))),
                     "ordinary_exact_checked": int(m.get("ordinary_exact_checked", 0) or 0),
                     "local_exact_checked": int(m.get("local_exact_checked", 0) or 0),
                     "local_refinement_candidates": int(m.get("local_refinement_candidates", 0) or 0),
                     "local_refinement_checked": int(m.get("local_refinement_checked", 0) or 0),
                     "accepted_via_local": bool(m.get("accepted_via_local", False)),
                     "duplicate_exact_attempts": int(m.get("duplicate_exact_attempts", 0) or 0),
                     "first_feasible_rank": m.get("first_feasible_rank"),
                     "first_accepted_rank": m.get("first_accepted_rank"),
                     "rejection_reason": m.get("rejection_reason"),
                     "rejection_counts": m.get("rejection_counts", {}),
                     "budget_exhausted": bool(m.get("budget_exhausted")),
                     "early_stop_reason": m.get("early_stop_reason"),
                     "obstacle_aware_candidates_generated": int(m.get("obstacle_aware_candidates_generated", 0) or 0),
                     "obstacle_aware_checked": int(m.get("obstacle_aware_checked", 0) or 0),
                     "obstacle_aware_accepted": int(m.get("obstacle_aware_accepted", 0) or 0),
                     "stage_budget_log": m.get("stage_budget_log", []),
                     "local_seed_sources": m.get("local_seed_sources", [])}
                    for m in moves
                ],
            }
        rejection_counts = dict(Counter(row.get('rejected') for row in inspected if row.get('rejected')))
        candidate_ranks = [{"stage": 'v1', "rank": baseline_rank,
                            "rank_detail": baseline_rank_detail}]
        candidate_ranks += [{"stage": row.get('stage'), "rank": row.get('rank'),
                             "rank_detail": row.get('rank_detail')}
                            for row in inspected if row.get('rank') is not None]
        exact_budgets = {}
        if isinstance(arm_trace, dict):
            exact_budgets = arm_trace.get('exact_search_budgets', {}) or {}
        if not exact_budgets:
            exact_budgets = {'list': list(policy.upper_exact_budgets)
                             if policy.adaptive_upper_search else [5]}
        upper_budget = {side: budgets[side].summary() for side in budgets} if budgets else None
        selected_reason = None
        if label == 'v1':
            selected_reason = "no_candidate_accepted_better_than_baseline"
        else:
            selected_proposal = proposal_rows.get(label, {})
            selected_reason = selected_proposal.get('rank_detail') or {
                "stage": label, "rank": list(best[0]) if isinstance(best[0], tuple) else best[0]}
        fallback_reason = None
        if label == 'v1':
            fallback_reason = "no_candidate_accepted_better_than_baseline"
            if pending:
                fallback_reason += "; pending_contact_repair_not_recovered"
        elapsed_ms = (perf_counter() - start) * 1000.
        trace = {'mode': 'large' if large else 'small', 'chosen': label, 'frozen_hand_route': frozen_route,
                 'applied_route': route if label != 'v1' else frozen_route,
                 'rail_abstentions_considered': abstentions, 'lower': lower_trace,
                 'proposals': inspected, 'motion': motion,
                 'upper_seed': chosen_seed, 'stage_times_ms': {**stage_ms, 'total': elapsed_ms},
                 'root_candidate_z_mm': root_step, 'final_sole_recheck': tail,
                 'elapsed_ms': elapsed_ms, 'limits': limits.__dict__.copy(),
                 'solver_policy': policy.to_dict(),
                 'inferred_foot_intent': intent_details,
                 'plantar_before': plantar_before,
                 'plantar_after': plantar_after,
                 'hand_candidate_counts': hand_candidate_counts,
                 'candidate_ranks': candidate_ranks,
                 'exact_search_budget': exact_budgets,
                 'upper_budget': upper_budget,
                 'selected_candidate_reason': selected_reason,
                 'rejection_counts': rejection_counts,
                 'selected_candidate': label,
                 'fallback_reason': fallback_reason,
                 'visual_before': visual_before,
                 'visual_after': visual_after}
        return _copy_prediction({**result, **chosen, 'packed': pack_pose(chosen['pose'], chosen['translation']),
                                 'refiner_trace': trace})

    @torch.inference_mode()
    def _refine_joint(self, result, asset, evidence, *, policy=None, visual_context=None):
        from .lower_refiner import refine_lower_candidates
        from .upper_refiner import ExactBudget, upper_quality

        policy = resolve_policy(policy)
        validate_cad(asset)
        started = perf_counter()
        model = self.model
        baseline = {name: result[name] for name in ('pose', 'translation', 'vertices', 'joints')}
        frozen_route = list(result['trace']['route'])
        use_upper = all(side in asset.get('armrests', {}) for side in ('left', 'right'))
        route = frozen_route if use_upper else [2, 2]
        locked = locked_joint_ids(route)
        budgets = ({side: ExactBudget(max(policy.upper_exact_budgets)) for side in SIDES}
                   if policy.shared_upper_budget else None)
        raw_candidates, fallback_lower = refine_lower_candidates(
            model, result, asset, evidence, policy=policy,
            max_candidates=max(1, int(getattr(policy, 'lower_beam_width', 3))))
        lower_generated = 0
        for row in raw_candidates:
            lower_generated = max(lower_generated, int(row['trace'].get('lower_candidates_generated', 0) or 0))
        candidates = list(raw_candidates)[:max(1, int(getattr(policy, 'lower_beam_width', 3)))]
        if not candidates:
            candidates = [{
                'pose': result['pose'], 'translation': result['translation'],
                'trace': fallback_lower, 'candidate_id': 'lower_unchanged',
                'mode': fallback_lower.get('mode', 'unchanged'),
            }]
        else:
            lower_generated = max(lower_generated, len(candidates))

        def materialize(source):
            return {name: source[name] for name in ('pose', 'translation', 'vertices', 'joints')}

        def quality(bundle):
            upper = (upper_quality(model, bundle['pose'], bundle['translation'], asset, route,
                                   vertices=bundle['vertices'], semantic=policy.semantic_contact)
                     if use_upper else None)
            physics = upper['physics'] if upper else physical_metrics(bundle['vertices'], model.body, asset)
            return physics, upper

        base_lower_trace = candidates[0]['trace']
        base_bundle = materialize(baseline)
        baseline_physics, baseline_upper = quality(base_bundle)
        base_lift = torch.as_tensor(base_lower_trace.get('protecting_lift', [False, False]),
                                    device=result['pose'].device)
        base_confident = torch.as_tensor(base_lower_trace.get('confident_ground', [False, False]),
                                         device=result['pose'].device)
        base_intent = base_lower_trace.get('foot_intent')
        if not base_intent:
            base_intent = [{"side": SIDES[i], "state": "LIFTED" if bool(base_lift[i]) else (
                "PLANTED" if bool(base_confident[i]) else "UNCERTAIN"),
                "enough_visual": bool(base_confident[i])} for i in range(2)]
        base_planted = torch.tensor([row.get('state') == 'PLANTED' for row in base_intent],
                                    dtype=torch.bool, device=result['pose'].device)
        base_known = torch.tensor([bool(row.get('enough_visual', True)) or row.get('state') == 'PLANTED'
                                   for row in base_intent], dtype=torch.bool, device=result['pose'].device)

        def foot_summary(geometry):
            return (plantar_summary(geometry, base_lift, base_planted, base_known, base_intent)
                    if policy.dual_plantar else None)

        visual_enabled = bool(policy.visual_fidelity and visual_context)
        base_visual = self._visual(baseline, visual_context) if visual_enabled else {"status": "disabled"}
        base_plantar = foot_summary(baseline_physics)
        base_motion = trace_motion(baseline, baseline, model.body)
        baseline_rank, baseline_detail = candidate_rank_v2(
            baseline_physics, baseline_upper, base_motion, visual_wrist_mm=0.0,
            plantar=base_plantar, visual=base_visual, policy=policy, plantar_baseline=base_plantar)

        def quantize_rank(value):
            if isinstance(value, (tuple, list)):
                return tuple(quantize_rank(item) for item in value)
            if isinstance(value, bool):
                return value
            if isinstance(value, (int, float)):
                return round(float(value), 4)
            return value

        def evaluate_attempt(pred, lower_trace, candidate_id, stage_tag, attempt_index,
                             quota, used_this_call, core_trace):
            bundle = materialize(pred)
            physics, upper = quality(bundle)
            motion = trace_motion(baseline, bundle, model.body)
            visual = self._visual(bundle, visual_context) if visual_enabled else {"status": "disabled"}
            plantar = foot_summary(physics)
            mode = lower_trace.get('mode', 'small')
            limits = limits_for_lower_policy(policy, lower_trace)
            visual_mm = wrist_cue_error_mm(bundle['joints'], evidence, route) if mode == 'seated_root_and_legs' else 0.0
            rank, rank_detail = candidate_rank_v2(
                physics, upper, motion, visual_wrist_mm=visual_mm, plantar=plantar,
                visual=visual, policy=policy, plantar_baseline=base_plantar)
            rejected = None
            identical_baseline = (torch.equal(bundle['pose'], baseline['pose'])
                                  and torch.equal(bundle['translation'], baseline['translation']))
            if not torch.isfinite(bundle['pose']).all() or not torch.isfinite(bundle['translation']).all():
                rejected = 'non_finite'
            elif not torch.equal(bundle['pose'][locked], baseline['pose'][locked]):
                rejected = 'changed_frozen_joints'
            elif not identical_baseline:
                if (motion['root_xy_mm'] > .002 or abs(motion['root_z_mm']) > limits.root_mm + 1.e-4
                        or motion['joint_max_deg'] > limits.degrees + 1.e-4
                        or max(motion['wrist_mm']) > limits.wrist_mm + 1.e-4):
                    rejected = 'action_fidelity_bound'
                if rejected is None:
                    rejected = guard_geometry(baseline_physics, physics)
                if rejected is None:
                    rejected = guard_arms(baseline_upper, upper, policy=policy)
            complete = rejected is None
            if complete and use_upper:
                if not already_supported(upper, mode == 'seated_root_and_legs', policy=policy):
                    complete = False
                for hand in (upper or {}).get('hands', {}).values():
                    if hand.get('self_triangle_pairs') or hand.get('furniture_triangle_counts'):
                        complete = False
            if complete:
                if any(int(v) > 0 for v in (physics.get('intersecting_triangles_by_component') or {}).values()):
                    complete = False
                if physics.get('components_enclosed_by_human_mesh'):
                    complete = False
                if float(physics.get('ground_penetration_mm', 0.0)) > TOL_MM + 1e-5:
                    complete = False
                gaps = [g for g in (physics.get('seat_gap_mm') or {}).values() if g is not None]
                if not gaps or min(gaps) < -TOL_MM or min(gaps) > SEAT_CAP_MM:
                    complete = False
            return {
                'pred': pred, 'bundle': bundle, 'physics': physics, 'upper': upper,
                'motion': motion, 'visual': visual, 'plantar': plantar,
                'rank': rank, 'rank_detail': rank_detail, 'rejected': rejected,
                'complete': bool(complete), 'candidate_id': candidate_id,
                'stage_tag': stage_tag, 'attempt_index': attempt_index, 'quota': quota,
                'exact_used_this_call': used_this_call, 'core_trace': core_trace,
                'core_chosen': core_trace.get('chosen'),
                'lower_mode': mode, 'lower_id': lower_trace.get('lower_candidate_id', candidate_id),
            }

        attempts = []

        def run_core(cand, quota, prefix, stage_tag):
            before = {side: budgets[side].unique_exact_candidates for side in SIDES} if budgets else {}
            if callable(getattr(self, '_refine_core', None)):
                pass
            pred = self._refine_core(
                result, asset, evidence, policy=policy, visual_context=visual_context,
                lower_override=(cand['pose'], cand['translation'], cand['trace']),
                call_quota=quota, branch_prefix=prefix, budgets=budgets)
            used = ({side: budgets[side].unique_exact_candidates - before[side] for side in SIDES}
                    if budgets else {})
            core_trace = pred.get('refiner_trace', {})
            info = evaluate_attempt(pred, cand['trace'], cand['candidate_id'], stage_tag,
                                    len(attempts), quota, used, core_trace)
            attempts.append(info)
            return info

        expanded_ids = []
        early_stop_reason = None
        primary = candidates[0]
        if len(candidates) == 1:
            primary_info = run_core(primary, None, f"{primary['candidate_id']}:", 'primary')
            expanded_ids.append(primary['candidate_id'])
            early_stop_reason = 'single_lower_candidate_full_budget'
        else:
            primary_info = run_core(primary, int(policy.joint_primary_cap),
                                    f"{primary['candidate_id']}:", 'primary')
            expanded_ids.append(primary['candidate_id'])
            if primary_info['complete']:
                early_stop_reason = 'primary_complete'
            else:
                for index, cand in enumerate(candidates[1:], 1):
                    if budgets is not None and all(
                            budgets[side].unique_exact_candidates >= budgets[side].max_unique for side in SIDES):
                        early_stop_reason = 'budget_exhausted_before_alternate'
                        break
                    info = run_core(cand, int(policy.joint_alternate_cap),
                                    f"{cand['candidate_id']}:alt{index}:", f'alternate_{index}')
                    expanded_ids.append(cand['candidate_id'])
                    if info['complete']:
                        early_stop_reason = 'alternate_complete'
                        break
                if early_stop_reason is None:
                    if not any(a['complete'] for a in attempts) and budgets is not None and any(
                            budgets[side].unique_exact_candidates < budgets[side].max_unique for side in SIDES):
                        best_attempt = min(
                            attempts,
                            key=lambda a: (a['rejected'] is not None, quantize_rank(a['rank']),
                                           a['candidate_id'], a['attempt_index']))
                        cand = next(c for c in candidates if c['candidate_id'] == best_attempt['candidate_id'])
                        run_core(cand, int(max(policy.upper_exact_budgets)),
                                 f"{cand['candidate_id']}:realloc:", 'reallocation')
                        early_stop_reason = 'remaining_budget_reallocated_to_best_promise'
                    else:
                        early_stop_reason = 'alternates_exhausted'

        selectable = [a for a in attempts if a['rejected'] is None]
        if not selectable:
            selectable = attempts
        chosen = min(selectable, key=lambda a: (
            quantize_rank(a['rank']), a['candidate_id'], a['attempt_index']))
        result_out = _copy_prediction(chosen['pred'])
        result_out['packed'] = pack_pose(result_out['pose'], result_out['translation'])
        result_out['refined_pose'] = result_out['pose']
        result_out['refined_translation'] = result_out['translation']
        result_out['refined_vertices'] = result_out['vertices']
        result_out['refined_joints'] = result_out['joints']

        trace = dict(chosen['core_trace'])
        trace['all_attempt_counts'] = [
            a['core_trace'].get('hand_candidate_counts', {}) for a in attempts]
        rejection_counts = Counter(trace.get('rejection_counts') or {})
        for attempt in attempts:
            rejection_counts.update(attempt['core_trace'].get('rejection_counts') or {})
        upper_branch_count = 0
        for attempt in attempts:
            hc = attempt['core_trace'].get('hand_candidate_counts') or {}
            for side_data in hc.values():
                upper_branch_count += len(side_data.get('branches') or [])
        exact_total = {}
        exact_attempts_total = {}
        unique_exact = {}
        ordinary_exact = {}
        local_exact = {}
        if budgets is not None:
            for side in SIDES:
                summary = budgets[side].summary()
                exact_attempts_total[side] = int(summary['exact_checked_total'])
                exact_total[side] = int(summary['unique_exact_candidates'])
                unique_exact[side] = int(summary['unique_exact_candidates'])
                ord_count = 0
                loc_count = 0
                for branch, count in summary['unique_exact_per_branch'].items():
                    if ':local' in branch:
                        loc_count += int(count)
                    else:
                        ord_count += int(count)
                ordinary_exact[side] = ord_count
                local_exact[side] = loc_count
        attempts_trace = []
        for attempt in attempts:
            lower_trace = next((c['trace'] for c in candidates
                                if c['candidate_id'] == attempt['candidate_id']), {})
            attempts_trace.append({
                'candidate_id': attempt['candidate_id'],
                'stage_tag': attempt['stage_tag'],
                'attempt_index': attempt['attempt_index'],
                'quota': attempt['quota'],
                'exact_used_this_call': attempt['exact_used_this_call'],
                'lower_mode': attempt['lower_mode'],
                'lower_root_z_delta_mm': lower_trace.get('root_z_delta_mm'),
                'lower_selected_candidate_ids': lower_trace.get('selected_candidate_ids'),
                'core_chosen': attempt['core_chosen'],
                'core_fallback_reason': attempt['core_trace'].get('fallback_reason'),
                'rejected': attempt['rejected'],
                'complete': attempt['complete'],
                'rank': attempt['rank'],
                'rank_detail': attempt['rank_detail'],
                'rejection_counts': attempt['core_trace'].get('rejection_counts') or {},
            })
        joint_summary = {
            'selected_lower_candidate_id': chosen['candidate_id'],
            'lower_candidates_generated': int(lower_generated),
            'lower_candidates_retained': int(len(candidates)),
            'lower_candidates_expanded': int(len(set(a['candidate_id'] for a in attempts))),
            'lower_candidates_expanded_order': list(dict.fromkeys(a['candidate_id'] for a in attempts)),
            'lower_reallocation_runs': int(sum(1 for a in attempts if a['stage_tag'] == 'reallocation')),
            'upper_branch_count': int(upper_branch_count),
            'exact_checked_total_per_hand': exact_total,
            'exact_attempts_total_per_hand': exact_attempts_total,
            'unique_exact_per_hand': unique_exact,
            'ordinary_exact_per_hand': ordinary_exact,
            'local_exact_per_hand': local_exact,
            'terminal_rejection_reasons': dict(rejection_counts),
            'selected_reason': {
                'joint_rank': quantize_rank(chosen['rank']),
                'core_chosen': chosen['core_chosen'],
                'lower_candidate_id': chosen['candidate_id'],
                'attempt_stage': chosen['stage_tag'],
            },
            'fallback_reason': (chosen['core_trace'].get('fallback_reason')
                                if chosen['core_chosen'] == 'v1' else None),
            'early_stop_reason': early_stop_reason,
            'budget_summary': {side: budgets[side].summary() for side in SIDES} if budgets else None,
            'attempts': attempts_trace,
            'elapsed_ms': (perf_counter() - started) * 1000.0,
        }
        trace.update({
            'selected_lower_candidate_id': joint_summary['selected_lower_candidate_id'],
            'lower_candidates_generated': joint_summary['lower_candidates_generated'],
            'lower_candidates_retained': joint_summary['lower_candidates_retained'],
            'lower_candidates_expanded': joint_summary['lower_candidates_expanded'],
            'upper_branch_count': joint_summary['upper_branch_count'],
            'exact_checked_total_per_hand': exact_total,
            'exact_attempts_total_per_hand': exact_attempts_total,
            'unique_exact_per_hand': unique_exact,
            'ordinary_exact_per_hand': ordinary_exact,
            'local_exact_per_hand': local_exact,
            'terminal_rejection_reasons': dict(rejection_counts),
            'selected_reason': joint_summary['selected_reason'],
            'fallback_reason': joint_summary['fallback_reason'],
            'joint_search': joint_summary,
            'elapsed_ms': joint_summary['elapsed_ms'],
        })
        result_out['refiner_trace'] = trace
        result_out['joint_search'] = joint_summary
        return result_out
