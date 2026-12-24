"""Contact-constrained lower-body correction for a frozen Unified v1 mesh."""

from itertools import product
import math
from time import perf_counter

import numpy as np
import torch

from azimuth.core.collision import TRIANGLE_TOLERANCE_M, assess_mesh, triangle_box_hits
from azimuth.prediction.unified import axis_angle_to_matrix, seat_gap
from azimuth.solver.policy import LEGACY, resolve_policy


SIDES = ("left", "right")
LEGS = ((1, 4, 7), (2, 5, 8))
LOCKED = sorted(set(range(55)).difference(*LEGS))
PLANT_LOW_M, PLANT_HIGH_M = 0.0003, 0.0015
PLANT_GOAL_M = 0.0008
SEAT_LOW_M, SEAT_HIGH_M = 0.001, 0.002
LIFT_GAP_M = 0.015
SYNTH_CONTACT_M = 0.008
FLOATING_M = 0.020
ROOT_LIMIT_M = 0.100

# Course-5 dual-plantar evaluation thresholds (kept separate from solver targets).
PLANT_EVAL_LOW_M = -0.0001
PLANT_EVAL_HIGH_M = 0.008
LIFT_EVAL_M = 0.015
PITCH_FACTORS = (0.0, 0.5, 1.0, 1.25)
PITCH_OFFSETS_DEG = (0.0, -2.0, 2.0)
DUAL_TARGET_GAPS_M = (0.0005, 0.0008, 0.0012)
DUAL_XY_LIMIT_M = 0.0025
# Course-6.2 frozen numeric-equivalence and beam diversity scales.
STABLE_LEN_EQUIV_M = 5e-5          # 0.05 mm, >400x float32 ULP at 1 m
STABLE_ANGLE_EQUIV_DEG = 0.10      # degrees
LOWER_BEAM_DIFF_M = 2e-4           # 0.2 mm actual candidate difference
LOWER_BEAM_DIFF_DEG = 0.2          # degrees actual candidate difference


def score_plantar_candidate(*, pose, translation, side, heel_gap_m, forefoot_gap_m,
                            target_gap_m, support_center_m, angle_max_deg,
                            knee_hint_offset_m, root_shift_m, intent_state,
                            candidate_id, center_shift_m=0.0, ankle_motion_m=0.0,
                            extra_failures=()):
    """Separate hard physical feasibility from quantized, transitive stable ranking."""
    heel_gap_m = float(heel_gap_m)
    forefoot_gap_m = float(forefoot_gap_m)
    target_gap_m = float(target_gap_m)
    angle_max_deg = float(angle_max_deg)
    knee_hint_offset_m = float(knee_hint_offset_m)
    root_shift_m = float(root_shift_m)
    center_shift_m = float(center_shift_m)
    ankle_motion_m = float(ankle_motion_m)
    reasons = [str(reason) for reason in extra_failures]
    pose_values = pose.detach().cpu().numpy() if torch.is_tensor(pose) else np.asarray(pose)
    trans_values = translation.detach().cpu().numpy() if torch.is_tensor(translation) else np.asarray(translation)
    if not np.isfinite(pose_values).all() or not np.isfinite(trans_values).all():
        reasons.append("non_finite_pose")
    if not all(math.isfinite(value) for value in (heel_gap_m, forefoot_gap_m, target_gap_m,
                                                  angle_max_deg, knee_hint_offset_m, root_shift_m,
                                                  center_shift_m, ankle_motion_m)):
        reasons.append("non_finite_metric")
    if intent_state == "PLANTED":
        heel_low, heel_high = PLANT_LOW_M - 1e-6, PLANT_HIGH_M + 1e-6
        fore_low, fore_high = PLANT_LOW_M - 1e-6, PLANT_HIGH_M + 1e-6
        if not (heel_low <= heel_gap_m <= heel_high):
            reasons.append("heel_outside_plant_window")
        if not (fore_low <= forefoot_gap_m <= fore_high):
            reasons.append("forefoot_outside_plant_window")
        violations = [max(PLANT_LOW_M - heel_gap_m, 0.0, heel_gap_m - PLANT_HIGH_M),
                      max(PLANT_LOW_M - forefoot_gap_m, 0.0, forefoot_gap_m - PLANT_HIGH_M)]
        margins = [min(heel_gap_m - PLANT_LOW_M, PLANT_HIGH_M - heel_gap_m),
                   min(forefoot_gap_m - PLANT_LOW_M, PLANT_HIGH_M - forefoot_gap_m)]
    else:
        minimum = min(heel_gap_m, forefoot_gap_m)
        if not (PLANT_LOW_M - 1e-6 <= minimum <= PLANT_HIGH_M + 1e-6):
            reasons.append("minimum_outside_plant_window")
        violations = [max(PLANT_LOW_M - minimum, 0.0, minimum - PLANT_HIGH_M)]
        margins = [min(minimum - PLANT_LOW_M, PLANT_HIGH_M - minimum)]
    if angle_max_deg > 15.0 + 1e-4:
        reasons.append("angle_limit")
    feasible = not reasons
    physical_margin = float(min(margins)) if margins else -1.0
    violation = max(violations)
    plantar_residual_mm = float(violation * 1000.0)
    tilt_mm = float(abs(heel_gap_m - forefoot_gap_m) * 1000.0)
    mean_gap_mm = float(0.5 * (heel_gap_m + forefoot_gap_m) * 1000.0)
    target_residual_mm = float(abs(mean_gap_mm - target_gap_m * 1000.0))
    motion_cost = float(angle_max_deg + 1000.0 * (abs(knee_hint_offset_m) + ankle_motion_m
                                                  + abs(root_shift_m)))
    visual_cost = float(center_shift_m * 1000.0)
    length_mm = STABLE_LEN_EQUIV_M * 1000.0
    plantar_bin = int(round(plantar_residual_mm / length_mm))
    tilt_bin = int(round(tilt_mm / length_mm))
    target_bin = int(round(target_residual_mm / length_mm))
    angle_bin = int(round(angle_max_deg / STABLE_ANGLE_EQUIV_DEG))
    knee_bin = int(round(abs(knee_hint_offset_m) * 1000.0 / length_mm))
    root_bin = int(round(abs(root_shift_m) * 1000.0 / length_mm))
    visual_bin = int(round(visual_cost / length_mm))
    stable_rank_key = (0 if feasible else 1, tuple(sorted(reasons)), plantar_bin, tilt_bin,
                       target_bin, angle_bin, knee_bin, root_bin, visual_bin, str(candidate_id))
    return {
        "feasible": bool(feasible),
        "hard_failure_reasons": sorted(set(reasons)),
        "physical_margin": physical_margin,
        "plantar_residual_mm": plantar_residual_mm,
        "tilt_gap_mm": tilt_mm,
        "target_residual_mm": target_residual_mm,
        "motion_cost": motion_cost,
        "visual_cost": visual_cost,
        "stable_rank_key": stable_rank_key,
        "stable_components": (0 if feasible else 1, plantar_bin, tilt_bin, target_bin,
                              angle_bin, knee_bin, root_bin, visual_bin),
        "candidate_id": str(candidate_id),
        "side": int(side), "intent_state": str(intent_state),
        "heel_gap_m": heel_gap_m, "forefoot_gap_m": forefoot_gap_m,
        "target_gap_m": target_gap_m, "support_center_m": list(support_center_m),
    }


def _lower_pose_translation_diff(pose_a, translation_a, pose_b, translation_b):
    degree = float(_joint_changes_deg(pose_a, pose_b).max()) if torch.is_tensor(pose_a) else 0.0
    trans = float((torch.as_tensor(translation_a, dtype=torch.float64)
                   - torch.as_tensor(translation_b, dtype=torch.float64)).norm()) if torch.is_tensor(translation_a) else float(np.linalg.norm(np.asarray(translation_a) - np.asarray(translation_b)))
    return degree, trans


def _details_metadata_diff(details_a, details_b):
    max_len = 0.0
    max_deg = 0.0
    for key in ("selected_target_gaps_mm", "selected_knee_hint_forward_m", "selected_theta_deg"):
        a = details_a.get(key) or {}
        b = details_b.get(key) or {}
        for side in set(a) | set(b):
            if side not in a or side not in b:
                continue
            try:
                value_a, value_b = float(a[side]), float(b[side])
            except (TypeError, ValueError):
                continue
            if "theta" in key:
                max_deg = max(max_deg, abs(value_a - value_b))
            elif "knee" in key:
                max_len = max(max_len, abs(value_a - value_b))
            else:
                max_len = max(max_len, abs(value_a - value_b) / 1000.0)
    return max_len, max_deg


def _beam_candidate_distinct(pose, translation, details, existing):
    for q, t, d in existing:
        deg, trans = _lower_pose_translation_diff(pose, translation, q, t)
        meta_len, meta_deg = _details_metadata_diff(details, d)
        if deg > LOWER_BEAM_DIFF_DEG or trans > LOWER_BEAM_DIFF_M:
            continue
        if meta_deg > LOWER_BEAM_DIFF_DEG or meta_len > LOWER_BEAM_DIFF_M:
            continue
        return False
    return True


def _seat_support(asset, q, count):
    seat = asset["seat_contact"]
    values = [asset["floor_z"], seat["z"], *seat["x"], *seat["y"]]
    return q.new_tensor(values).expand(count, -1)


def _support_minima(geometry, asset, surface):
    n = len(surface)
    support = _seat_support(asset, surface, n)
    floors = geometry.sole_minima(surface, support[:, 0]).reshape(n, 2, 2)
    seat, valid = seat_gap(surface.index_select(1, geometry.seat), support)
    return floors, seat, valid


def _stations(geometry, surface):
    stations = []
    for side in SIDES:
        for patch in ("heel", "forefoot"):
            vertices = surface.index_select(1, getattr(geometry, f"{side}_{patch}"))
            ids = vertices[..., 2].topk(6, largest=False).indices
            stations.append(vertices.gather(1, ids.unsqueeze(-1).expand(-1, -1, 3)).mean(1))
    return torch.stack(stations, dim=1).reshape(len(surface), 2, 2, 3)


def _lower_collisions(body, vertices, asset):
    faces = np.asarray(body.faces)
    weights = body.weights.detach().cpu().numpy()
    belongs = weights.argmax(1)
    lower = np.isin(belongs, [0, 1, 2, 4, 5, 7, 8, 10, 11])
    triangles = vertices.detach().cpu().numpy()[faces[lower[faces].any(axis=1)]]
    minimum, maximum = triangles.min(axis=1), triangles.max(axis=1)
    collisions = {}
    for box in asset["collision_boxes"]:
        low = np.asarray(box["min"],dtype=float) + TRIANGLE_TOLERANCE_M
        high = np.asarray(box["max"],dtype=float) - TRIANGLE_TOLERANCE_M
        overlap = ((minimum <= high) & (maximum >= low)).all(axis=1)
        hits = triangle_box_hits(triangles[overlap],box["min"],box["max"])
        if hits:
            collisions[box["name"]] = hits
    return collisions


def _measure(body, pose, translation, geometry, asset, *, vertices=None):
    skin = geometry(pose[None], translation[None])
    floor, seat, valid = _support_minima(geometry, asset, skin)
    full = body(pose, translation)[0] if vertices is None else vertices
    world_floor = full[..., 2].min() - float(asset["floor_z"])
    stations = _stations(geometry, skin)[0]
    return floor[0], seat[0], bool(valid[0]), float(world_floor), stations, full


def _summary(measured):
    floors, seat, valid, world_floor, stations, _ = measured
    return {"foot_region_gap_mm": (floors * 1000).tolist(),
            "foot_min_mm": (floors.amin(1) * 1000).tolist(),
            "seat_min_mm": float(seat * 1000) if valid else None,
            "full_mesh_floor_min_mm": world_floor * 1000,
            "foot_station_xy_m": stations[..., :2].tolist()}


def _intent_components(gaps, evidence, asset, probabilities):
    points = evidence.get("foot_xyz_m")
    valid = evidence.get("foot_valid")
    confidence = evidence.get("foot_confidence")
    enough = torch.zeros(2, dtype=torch.bool, device=gaps.device)
    relative = torch.zeros_like(gaps)
    if points is not None and valid is not None:
        masked = valid.reshape(2, 2).bool() & torch.isfinite(points.reshape(2, 2, 3)).all(-1)
        if confidence is not None:
            masked &= confidence.reshape(2, 2) >= 0.2
        enough = masked.any(dim=1)
        heights = points.reshape(2, 2, 3)[..., 2] - float(asset["floor_z"])
        relative = heights.masked_fill(~masked, float("inf")).amin(dim=1)
        relative = torch.where(enough, relative, torch.zeros_like(relative))
    signed_gap = gaps - gaps.flip(0)
    relative_gap = relative - relative.flip(0)
    # A clear positive unilateral pose is protected on a visible planted base.
    # When both float, require actual unilateral difference in both sources.
    supported = (gaps.flip(0) < 0.012) | (enough.all() & (relative_gap >= 0.008))
    lift = (signed_gap >= LIFT_GAP_M - 0.0005) & (gaps >= LIFT_GAP_M) & supported
    # Treat near-boundary elevated observations as deliberate until a direct
    # plantar proxy or the network's already-trained planted head agrees.
    visual_ground = enough & (relative <= 0.006)
    confident_ground = visual_ground.clone()
    if probabilities is not None:
        confident_ground |= probabilities >= 0.75
    return {
        "lift": lift, "confident_ground": confident_ground, "enough": enough,
        "relative": relative, "visual_ground": visual_ground,
        "prob_ground": (probabilities >= 0.75) if probabilities is not None else torch.zeros_like(lift),
        "probabilities": probabilities,
    }


def _intent(gaps, evidence, asset, probabilities):
    """Separate absolute floor bias from a lift supported by both pose and observations."""
    parts = _intent_components(gaps, evidence, asset, probabilities)
    return parts["lift"], parts["confident_ground"], parts["enough"], parts["relative"]


def _classify_intent(parts, gaps):
    lift, confident = parts["lift"], parts["confident_ground"]
    enough, relative = parts["enough"], parts["relative"]
    probabilities = parts["probabilities"]
    min_gap = gaps
    soft_probability = (probabilities >= 0.60) if probabilities is not None else torch.zeros_like(lift)
    soft_ground = ((~lift) & (min_gap >= -0.003) & (min_gap <= 0.010)
                   & ((enough & (relative <= 0.008))
                      | soft_probability
                      | (lift.flip(0) & enough & (relative <= 0.012))))
    details = []
    for i, side in enumerate(SIDES):
        lifted = bool(lift[i])
        grounded = bool(confident[i] or soft_ground[i])
        observed = bool(enough[i])
        visual_ground = bool(parts["visual_ground"][i])
        soft = bool(soft_ground[i] and not confident[i])
        prob = None if probabilities is None else float(probabilities[i])
        probability_ground = prob is not None and prob >= 0.75
        conflict = lifted and grounded
        sources = []
        if lifted:
            state = "LIFTED"
            if observed:
                sources.append("pose_unilateral_gap+visual_relative_height")
            else:
                sources.append("pose_unilateral_gap")
            reason = "clear unilateral lift protected before ground correction"
            if conflict:
                reason = "lift conflicts with ground evidence; lift evidence takes priority"
        elif grounded:
            state = "PLANTED"
            if observed and visual_ground:
                sources.append("visual_near_floor")
            if probability_ground:
                sources.append("network_planted_probability")
            if soft:
                combined = []
                if observed and float(relative[i]) <= 0.008:
                    combined.append("pose_near_floor+visual_relative<=8mm")
                if prob is not None and prob >= 0.60:
                    combined.append("network_probability>=0.60")
                if bool(lift[1 - i]) and observed and float(relative[i]) <= 0.012:
                    combined.append("other_foot_lifted+visual_relative<=12mm")
                sources.append("soft_combined:" + "+".join(combined))
            if not sources:
                sources.append("existing_intent_threshold")
            reason = ("near-floor observation and/or network planted head" if not soft else
                      "combined pose/visual/probability evidence indicates planted foot")
        else:
            state = "UNCERTAIN"
            if not observed:
                sources.append("visual_measurement_missing_or_low_confidence")
            else:
                sources.append("visual_far_from_floor_or_ambiguous")
            if probabilities is None:
                sources.append("network_probability_unavailable")
            else:
                sources.append(f"network_planted_probability={prob:.3f}")
            reason = "intent uncertain; only clear ground penetration may be corrected"
        details.append({
            "side": side,
            "state": state,
            "evidence_source": "+".join(sources),
            "decision_reason": reason,
            "conflict_lift_vs_ground": bool(conflict),
            "enough_visual": observed,
            "visual_ground": visual_ground,
            "soft_combined": soft,
            "planted_probability": prob,
            "relative_visual_gap_m": float(relative[i]) if bool(torch.isfinite(relative[i])) else None,
            "signed_gap_vs_other_m": float(gaps[i] - gaps[1 - i]),
            "gap_m": float(gaps[i]),
        })
    return details


def plantar_quality(floor_m, lift_mask, planted_mask, known_mask):
    """Evaluate heel/forefoot support from both plantar regions without amin() loss."""
    floor_m = torch.as_tensor(floor_m, dtype=torch.float32)
    lift = torch.as_tensor(lift_mask, dtype=torch.bool)
    planted = torch.as_tensor(planted_mask, dtype=torch.bool)
    known = torch.as_tensor(known_mask, dtype=torch.bool)
    heel = floor_m[:, 0]
    forefoot = floor_m[:, 1]
    low, high = PLANT_EVAL_LOW_M, PLANT_EVAL_HIGH_M
    zero = torch.zeros_like(heel)

    def violation(gap):
        return torch.maximum(torch.maximum(low - gap, zero), gap - high)

    minimum = torch.minimum(heel, forefoot)
    maximum = torch.maximum(heel, forefoot)
    planted_violation = torch.maximum(violation(heel), violation(forefoot))
    lift_violation = (LIFT_EVAL_M - minimum).clamp_min(0.0)
    planted_pass = (heel >= low) & (heel <= high) & (forefoot >= low) & (forefoot <= high)
    lift_pass = minimum >= LIFT_EVAL_M
    statuses = []
    for i in range(2):
        if bool(lift[i]):
            statuses.append("LIFTED")
        elif bool(planted[i]):
            statuses.append("PLANTED")
        elif bool(known[i]):
            statuses.append("UNCERTAIN")
        else:
            statuses.append("UNCERTAIN")
    return {
        "heel_gap_m": heel,
        "forefoot_gap_m": forefoot,
        "min_gap_m": minimum,
        "max_gap_m": maximum,
        "tilt_gap_m": (heel - forefoot).abs(),
        "ground_penetration_m": (-minimum).clamp_min(0.0),
        "planted_violation_m": planted_violation,
        "lift_violation_m": lift_violation,
        "planted_pass": planted_pass,
        "lift_pass": lift_pass,
        "intent_status": statuses,
    }


def _plantar_report(floor, lift, planted, known, intent_details):
    quality = plantar_quality(floor, lift, planted, known)
    rows = []
    for i, side in enumerate(SIDES):
        lifted = bool(lift[i])
        detail = intent_details[i] if intent_details else {"state": "LIFTED" if lifted else (
            "PLANTED" if bool(planted[i]) else "UNCERTAIN"), "evidence_source": "derived"}
        if lifted:
            violation = float(quality["lift_violation_m"][i])
            passed = bool(quality["lift_pass"][i])
        else:
            violation = float(quality["planted_violation_m"][i])
            passed = bool(quality["planted_pass"][i])
        rows.append({
            "side": side,
            "heel_gap_mm": float(quality["heel_gap_m"][i]) * 1000.0,
            "forefoot_gap_mm": float(quality["forefoot_gap_m"][i]) * 1000.0,
            "min_gap_mm": float(quality["min_gap_m"][i]) * 1000.0,
            "max_gap_mm": float(quality["max_gap_m"][i]) * 1000.0,
            "tilt_gap_mm": float(quality["tilt_gap_m"][i]) * 1000.0,
            "ground_penetration_mm": float(quality["ground_penetration_m"][i]) * 1000.0,
            "intended_state": detail["state"],
            "evidence_source": detail.get("evidence_source", "derived"),
            "support_violation_mm": violation * 1000.0,
            "support_status": "PASS" if passed else "FAIL",
        })
    return rows


def _joint_changes_deg(before, after):
    previous = axis_angle_to_matrix(before.double())
    current = axis_angle_to_matrix(after.double())
    relative = previous.transpose(-1, -2) @ current
    cosine = ((relative.diagonal(dim1=-1, dim2=-2).sum(-1) - 1.) / 2.).clamp(-1., 1.)
    degrees = torch.rad2deg(cosine.acos())
    return torch.where((before == after).all(-1), torch.zeros_like(degrees), degrees)


def _foot_lateral_axis(stations, side):
    heel = stations[side, 0].detach().cpu().numpy().astype(float)
    fore = stations[side, 1].detach().cpu().numpy().astype(float)
    delta = fore - heel
    horizontal = np.array([delta[0], delta[1], 0.0])
    norm = float(np.linalg.norm(horizontal))
    if not np.isfinite(norm) or norm < 1e-4:
        return None
    forward = horizontal / norm
    up = np.array([0.0, 0.0, 1.0])
    lateral = np.cross(forward, up)
    length = float(np.linalg.norm(lateral))
    if length < 1e-6:
        return None
    return lateral / length


def _pitch_angles(theta_est, max_pitch_deg):
    limit = math.radians(float(max_pitch_deg))
    out, seen = [], set()
    for factor in PITCH_FACTORS:
        for offset in PITCH_OFFSETS_DEG:
            value = float(np.clip(factor * theta_est + math.radians(offset), -limit, limit))
            key = round(math.degrees(value), 2)
            if key in seen:
                continue
            seen.add(key)
            out.append(value)
    out.sort(key=lambda value: (abs(value - theta_est), abs(value)))
    return out


def _dual_use_mask(floor, lift, planted, known, confident, *, edge_active, strict_window):
    gaps = floor.amin(dim=1)
    quality = plantar_quality(floor, lift, planted, known)
    solver_pass = (floor >= PLANT_LOW_M) & (floor <= PLANT_HIGH_M)
    solver_pass = solver_pass[:, 0] & solver_pass[:, 1]
    near_ground = (gaps >= -0.003) & (gaps <= 0.010)
    if strict_window:
        planted_fix = (~lift) & planted & (~solver_pass) & near_ground
    else:
        buried = (gaps >= -0.003) & (gaps < -0.0001)
        dual_fail = (~lift) & planted & (~quality["planted_pass"]) & near_ground
        fringe = (gaps > SYNTH_CONTACT_M) & (gaps <= 0.010) & confident & edge_active
        planted_fix = buried | dual_fail | fringe
        planted_fix = planted_fix & (~lift)
        # Legacy fringe also applied to uncertain sides when confident; confident implies PLANTED here.
        planted_fix = planted_fix & (planted | buried)
    uncertain_pen = (~lift) & (~planted) & (gaps >= -0.003) & (gaps < -0.0001)
    use = planted_fix | uncertain_pen
    return use, quality


def _dual_side_candidates(decoder, geometry, pose, translation, floor, stations, asset, side, *,
                          intent_state, angle_limit_deg=15.0, max_pitch_deg=12.0,
                          xy_limit_m=DUAL_XY_LIMIT_M, iterations=4,
                          target_gaps=DUAL_TARGET_GAPS_M, knee_forward_offsets=(0.0,),
                          stable_lower=False, root_shift_m=0.0):
    knee0, ankle0, frame0 = decoder.targets(pose[None], translation[None])
    gaps = floor[side]
    lateral = _foot_lateral_axis(stations, side)
    if lateral is None:
        return [], {"reason": "degenerate_foot_long_axis"}
    d_xy = float((stations[side, 1, :2] - stations[side, 0, :2]).norm())
    theta_est = math.atan2(float(gaps[0] - gaps[1]), max(d_xy, 1e-4))
    original_station_xy = stations[side, :, :2].clone()
    original_center_xy = stations[side].mean(0)[:2]
    columns = list(LEGS[side])
    if intent_state == "PLANTED":
        angles = _pitch_angles(theta_est, max_pitch_deg)
        targets = tuple(target_gaps)
    else:
        angles = [0.0]
        targets = tuple(target_gaps[:2])
    results = []
    rejected_local = 0
    for knee_offset in tuple(float(value) for value in knee_forward_offsets):
        knee_hint = knee0.clone()
        knee_hint[0, side, 1] += knee_offset
        for angle in angles:
            axis_angle = torch.tensor(lateral * float(angle), dtype=pose.dtype, device=pose.device)
            rotation_delta = axis_angle_to_matrix(axis_angle)
            frame_target = rotation_delta @ frame0[0, side].to(rotation_delta.dtype)
            for target_gap in targets:
                ankle_pos = ankle0[0, side].clone()
                frame_current = frame_target.clone()
                applied_angle = float(angle)
                last = None
                for step in range(iterations + 1):
                    ankle_batch = ankle0.clone()
                    ankle_batch[0, side] = ankle_pos
                    frame_batch = frame0.clone()
                    frame_batch[0, side] = frame_current
                    solved, reachable = decoder(pose[None], translation[None], ankle_batch, frame_batch,
                                                knee_hint=knee_hint)
                    if not bool(reachable[0, side]):
                        break
                    candidate = pose.clone()
                    candidate[columns] = solved[0, columns]
                    degrees = _joint_changes_deg(pose, candidate)[columns]
                    angle_max = float(degrees.max())
                    if not bool(torch.isfinite(candidate).all()) or angle_max > angle_limit_deg + 1e-4:
                        break
                    skin = geometry(candidate[None], translation[None])
                    sampled_floor, _, _ = _support_minima(geometry, asset, skin)
                    sampled_stations = _stations(geometry, skin)[0]
                    side_floor = sampled_floor[0, side]
                    xy_shift = (sampled_stations[side, :, :2] - original_station_xy).norm(dim=-1)
                    center_shift = (sampled_stations[side].mean(0)[:2] - original_center_xy).norm()
                    last = {
                        "pose": candidate, "floor": side_floor, "stations": sampled_stations,
                        "angle_max_deg": angle_max, "xy_shift_max_mm": float(xy_shift.max()) * 1000.0,
                        "center_xy_shift_mm": float(center_shift) * 1000.0,
                        "step": step, "ankle_z_delta_mm": float((ankle_pos[2] - ankle0[0, side, 2]) * 1000.0),
                        "ankle_xy_delta_mm": float((ankle_pos[:2] - ankle0[0, side, :2]).norm() * 1000.0),
                    }
                    mean_gap = float(0.5 * (side_floor[0] + side_floor[1])) if intent_state == "PLANTED" else float(side_floor.amin())
                    dz = float(target_gap) - mean_gap
                    if intent_state == "PLANTED":
                        horizontal = sampled_stations[side, 1, :2] - sampled_stations[side, 0, :2]
                        residual = math.atan2(float(side_floor[0] - side_floor[1]),
                                              max(float(horizontal.norm()), 1e-4))
                    else:
                        residual = 0.0
                    converged = abs(dz) <= 2e-5 and abs(residual) <= math.radians(0.05)
                    if converged or step == iterations:
                        break
                    ankle_pos = ankle_pos.clone()
                    ankle_pos[2] += dz
                    if intent_state == "PLANTED" and abs(residual) > 1e-7:
                        remaining = math.radians(max_pitch_deg) - abs(applied_angle)
                        delta_angle = math.copysign(min(abs(residual), max(remaining, 0.0)), residual)
                        if abs(delta_angle) > 1e-7:
                            rotation_residual = axis_angle_to_matrix(
                                torch.tensor(lateral * delta_angle, dtype=pose.dtype, device=pose.device))
                            frame_current = rotation_residual @ frame_current
                            applied_angle += delta_angle
                    center_delta = original_center_xy - sampled_stations[side].mean(0)[:2]
                    ankle_pos[:2] += center_delta
                if last is None:
                    rejected_local += 1
                    continue
                side_floor = last["floor"]
                heel_gap, fore_gap = float(side_floor[0]), float(side_floor[1])
                xy_shift = last["xy_shift_max_mm"] / 1000.0
                center_shift = last["center_xy_shift_mm"] / 1000.0
                if center_shift > xy_limit_m + 1e-6:
                    rejected_local += 1
                    continue
                if intent_state == "PLANTED":
                    heel_ok = PLANT_LOW_M - 1e-6 <= heel_gap <= PLANT_HIGH_M + 1e-6
                    fore_ok = PLANT_LOW_M - 1e-6 <= fore_gap <= PLANT_HIGH_M + 1e-6
                    if not (heel_ok and fore_ok):
                        rejected_local += 1
                        continue
                    violation = max(max(PLANT_LOW_M - heel_gap, 0.0, heel_gap - PLANT_HIGH_M),
                                    max(PLANT_LOW_M - fore_gap, 0.0, fore_gap - PLANT_HIGH_M))
                else:
                    minimum = min(heel_gap, fore_gap)
                    if not (PLANT_LOW_M - 1e-6 <= minimum <= PLANT_HIGH_M + 1e-6):
                        rejected_local += 1
                        continue
                    violation = max(0.0, PLANT_LOW_M - minimum, minimum - PLANT_HIGH_M)
                scored = score_plantar_candidate(
                    pose=last["pose"], translation=translation, side=side,
                    heel_gap_m=heel_gap, forefoot_gap_m=fore_gap, target_gap_m=target_gap,
                    support_center_m=last["stations"][side].mean(0)[:2].detach().cpu().tolist(),
                    angle_max_deg=last["angle_max_deg"],
                    knee_hint_offset_m=knee_offset, root_shift_m=root_shift_m,
                    intent_state=intent_state,
                    candidate_id=(f"s{side}:k{knee_offset * 1000.0:.3f}:"
                                  f"a{math.degrees(angle):.3f}:g{target_gap * 1000.0:.2f}"),
                    center_shift_m=center_shift,
                    ankle_motion_m=float((last["ankle_xy_delta_mm"] ** 2
                                          + last["ankle_z_delta_mm"] ** 2) ** 0.5) / 1000.0,
                )
                results.append({
                    "pose": last["pose"], "side": side,
                    "angle_deg": math.degrees(applied_angle),
                    "theta_est_deg": math.degrees(theta_est),
                    "knee_hint_forward_m": knee_offset,
                    "target_gap_mm": target_gap * 1000.0,
                    "angle_max_deg": last["angle_max_deg"],
                    "xy_shift_max_mm": last["xy_shift_max_mm"],
                    "center_xy_shift_mm": last["center_xy_shift_mm"],
                    "ankle_z_delta_mm": last["ankle_z_delta_mm"],
                    "ankle_xy_delta_mm": last["ankle_xy_delta_mm"],
                    "heel_gap_mm": heel_gap * 1000.0,
                    "forefoot_gap_mm": fore_gap * 1000.0,
                    "tilt_gap_mm": abs(heel_gap - fore_gap) * 1000.0,
                    "steps": last["step"],
                    "actual_knee_displacement_mm": float(
                        (decoder.targets(last["pose"][None], translation[None])[0][0, side]
                         - knee0[0, side]).norm() * 1000.0),
                    "ankle_target_offset_mm": [0.0, 0.0],
                    "parent_candidate_id": None,
                    "score": (violation, abs(heel_gap - fore_gap), last["angle_max_deg"], center_shift,
                              abs(knee_offset)),
                    "scored": scored,
                    "feasible": scored["feasible"],
                    "hard_failure_reasons": scored["hard_failure_reasons"],
                    "physical_margin": scored["physical_margin"],
                    "plantar_residual_mm": scored["plantar_residual_mm"],
                    "motion_cost": scored["motion_cost"],
                    "visual_cost": scored["visual_cost"],
                    "stable_rank_key": scored["stable_rank_key"],
                    "candidate_id": scored["candidate_id"],
                })
    if stable_lower:
        results.sort(key=lambda row: row["stable_rank_key"])
    else:
        results.sort(key=lambda row: row["score"])
    kept, keys, per_offset = [], set(), {}
    for row in results:
        if stable_lower:
            scored = row["scored"]
            length_mm = STABLE_LEN_EQUIV_M * 1000.0
            key = (int(round(row["knee_hint_forward_m"] * 1000.0 / length_mm)),
                   int(round(row["angle_deg"] / STABLE_ANGLE_EQUIV_DEG)),
                   int(round(row["heel_gap_mm"] / length_mm)),
                   int(round(row["forefoot_gap_mm"] / length_mm)))
        else:
            key = (row["knee_hint_forward_m"], round(row["angle_deg"], 1),
                   round(row["heel_gap_mm"], 2), round(row["forefoot_gap_mm"], 2))
        if key in keys:
            continue
        offset = row["knee_hint_forward_m"]
        if per_offset.get(offset, 0) >= 3:
            continue
        keys.add(key)
        per_offset[offset] = per_offset.get(offset, 0) + 1
        kept.append(row)
        if len(kept) >= 9:
            break
    kept.sort(key=(lambda row: row["stable_rank_key"]) if stable_lower else (lambda row: row["score"]))
    info = {
        "reason": None,
        "theta_est_deg": math.degrees(theta_est),
        "horizontal_foot_length_m": d_xy,
        "lateral_axis": lateral.tolist(),
        "pitch_angles_deg": [round(math.degrees(a), 3) for a in angles],
        "target_gaps_mm": [value * 1000.0 for value in targets],
        "knee_hint_offsets_m": [float(value) for value in knee_forward_offsets],
        "local_candidates_valid": len(results),
        "local_candidates_rejected": rejected_local,
    }
    return kept, info


def _dual_side_candidates_seat(decoder, geometry, pose, translation, floor, stations, asset, side, *,
                               intent_state, angle_limit_deg=15.0, max_pitch_deg=12.0,
                               xy_limit_m=DUAL_XY_LIMIT_M, iterations=4,
                               target_gaps=DUAL_TARGET_GAPS_M, knee_forward_offsets=(0.0,),
                               ankle_xy_offsets_m=((0.0, 0.0),), root_shift_m=0.0,
                               parent_candidate_id=None):
    """Seat-aware lower candidate generation with bounded root/knee/ankle diversity."""
    knee0, ankle0, frame0 = decoder.targets(pose[None], translation[None])
    gaps = floor[side]
    lateral = _foot_lateral_axis(stations, side)
    if lateral is None:
        return [], {"reason": "degenerate_foot_long_axis"}
    d_xy = float((stations[side, 1, :2] - stations[side, 0, :2]).norm())
    theta_est = math.atan2(float(gaps[0] - gaps[1]), max(d_xy, 1e-4))
    original_station_xy = stations[side, :, :2].clone()
    original_center_xy = stations[side].mean(0)[:2]
    columns = list(LEGS[side])
    if intent_state == "PLANTED":
        angles = _pitch_angles(theta_est, max_pitch_deg)
        targets = tuple(target_gaps)
    else:
        angles = [0.0]
        targets = tuple(target_gaps[:2])
    results = []
    rejected_local = 0
    offsets = tuple((float(x), float(y)) for x, y in ankle_xy_offsets_m)
    for knee_offset in tuple(float(value) for value in knee_forward_offsets):
        knee_hint = knee0.clone()
        knee_hint[0, side, 1] += knee_offset
        for angle in angles:
            axis_angle = torch.tensor(lateral * float(angle), dtype=pose.dtype, device=pose.device)
            rotation_delta = axis_angle_to_matrix(axis_angle)
            frame_target = rotation_delta @ frame0[0, side].to(rotation_delta.dtype)
            for target_gap in targets:
                for xy_offset in offsets:
                    xy_offset_t = torch.tensor(xy_offset, dtype=pose.dtype,
                                               device=pose.device) * 0.001
                    target_center_xy = original_center_xy + xy_offset_t
                    ankle_pos = ankle0[0, side].clone()
                    ankle_pos[:2] += xy_offset_t
                    frame_current = frame_target.clone()
                    applied_angle = float(angle)
                    last = None
                    for step in range(iterations + 1):
                        ankle_batch = ankle0.clone()
                        ankle_batch[0, side] = ankle_pos
                        frame_batch = frame0.clone()
                        frame_batch[0, side] = frame_current
                        solved, reachable = decoder(pose[None], translation[None], ankle_batch, frame_batch,
                                                    knee_hint=knee_hint)
                        if not bool(reachable[0, side]):
                            break
                        candidate = pose.clone()
                        candidate[columns] = solved[0, columns]
                        degrees = _joint_changes_deg(pose, candidate)[columns]
                        angle_max = float(degrees.max())
                        if not bool(torch.isfinite(candidate).all()) or angle_max > angle_limit_deg + 1e-4:
                            break
                        skin = geometry(candidate[None], translation[None])
                        sampled_floor, _, _ = _support_minima(geometry, asset, skin)
                        sampled_stations = _stations(geometry, skin)[0]
                        side_floor = sampled_floor[0, side]
                        xy_shift = (sampled_stations[side, :, :2] - original_station_xy).norm(dim=-1)
                        center_shift = (sampled_stations[side].mean(0)[:2] - original_center_xy).norm()
                        last = {
                            "pose": candidate, "floor": side_floor, "stations": sampled_stations,
                            "angle_max_deg": angle_max, "xy_shift_max_mm": float(xy_shift.max()) * 1000.0,
                            "center_xy_shift_mm": float(center_shift) * 1000.0,
                            "step": step, "ankle_z_delta_mm": float((ankle_pos[2] - ankle0[0, side, 2]) * 1000.0),
                            "ankle_xy_delta_mm": float((ankle_pos[:2] - ankle0[0, side, :2]).norm() * 1000.0),
                        }
                        mean_gap = float(0.5 * (side_floor[0] + side_floor[1])) if intent_state == "PLANTED" else float(side_floor.amin())
                        dz = float(target_gap) - mean_gap
                        if intent_state == "PLANTED":
                            horizontal = sampled_stations[side, 1, :2] - sampled_stations[side, 0, :2]
                            residual = math.atan2(float(side_floor[0] - side_floor[1]),
                                                  max(float(horizontal.norm()), 1e-4))
                        else:
                            residual = 0.0
                        converged = abs(dz) <= 2e-5 and abs(residual) <= math.radians(0.05)
                        if converged or step == iterations:
                            break
                        ankle_pos = ankle_pos.clone()
                        ankle_pos[2] += dz
                        if intent_state == "PLANTED" and abs(residual) > 1e-7:
                            remaining = math.radians(max_pitch_deg) - abs(applied_angle)
                            delta_angle = math.copysign(min(abs(residual), max(remaining, 0.0)), residual)
                            if abs(delta_angle) > 1e-7:
                                rotation_residual = axis_angle_to_matrix(
                                    torch.tensor(lateral * delta_angle, dtype=pose.dtype, device=pose.device))
                                frame_current = rotation_residual @ frame_current
                                applied_angle += delta_angle
                        center_delta = target_center_xy - sampled_stations[side].mean(0)[:2]
                        ankle_pos[:2] += center_delta
                    if last is None:
                        rejected_local += 1
                        continue
                    side_floor = last["floor"]
                    heel_gap, fore_gap = float(side_floor[0]), float(side_floor[1])
                    center_shift = last["center_xy_shift_mm"] / 1000.0
                    if center_shift > xy_limit_m + 1e-6:
                        rejected_local += 1
                        continue
                    if intent_state == "PLANTED":
                        heel_ok = PLANT_LOW_M - 1e-6 <= heel_gap <= PLANT_HIGH_M + 1e-6
                        fore_ok = PLANT_LOW_M - 1e-6 <= fore_gap <= PLANT_HIGH_M + 1e-6
                        if not (heel_ok and fore_ok):
                            rejected_local += 1
                            continue
                        violation = max(max(PLANT_LOW_M - heel_gap, 0.0, heel_gap - PLANT_HIGH_M),
                                        max(PLANT_LOW_M - fore_gap, 0.0, fore_gap - PLANT_HIGH_M))
                    else:
                        minimum = min(heel_gap, fore_gap)
                        if not (PLANT_LOW_M - 1e-6 <= minimum <= PLANT_HIGH_M + 1e-6):
                            rejected_local += 1
                            continue
                        violation = max(0.0, PLANT_LOW_M - minimum, minimum - PLANT_HIGH_M)
                    cid = (f"s{side}:x{xy_offset[0]:.3f}:y{xy_offset[1]:.3f}:"
                           f"k{knee_offset * 1000.0:.3f}:a{math.degrees(angle):.3f}:"
                           f"g{target_gap * 1000.0:.2f}")
                    scored = score_plantar_candidate(
                        pose=last["pose"], translation=translation, side=side,
                        heel_gap_m=heel_gap, forefoot_gap_m=fore_gap, target_gap_m=target_gap,
                        support_center_m=last["stations"][side].mean(0)[:2].detach().cpu().tolist(),
                        angle_max_deg=last["angle_max_deg"],
                        knee_hint_offset_m=knee_offset, root_shift_m=root_shift_m,
                        intent_state=intent_state, candidate_id=cid,
                        center_shift_m=center_shift,
                        ankle_motion_m=float((last["ankle_xy_delta_mm"] ** 2
                                              + last["ankle_z_delta_mm"] ** 2) ** 0.5) / 1000.0,
                    )
                    actual_knee = float(
                        (decoder.targets(last["pose"][None], translation[None])[0][0, side]
                         - knee0[0, side]).norm() * 1000.0)
                    results.append({
                        "pose": last["pose"], "side": side,
                        "angle_deg": math.degrees(applied_angle),
                        "theta_est_deg": math.degrees(theta_est),
                        "knee_hint_forward_m": knee_offset,
                        "target_gap_mm": target_gap * 1000.0,
                        "angle_max_deg": last["angle_max_deg"],
                        "xy_shift_max_mm": last["xy_shift_max_mm"],
                        "center_xy_shift_mm": last["center_xy_shift_mm"],
                        "ankle_z_delta_mm": last["ankle_z_delta_mm"],
                        "ankle_xy_delta_mm": last["ankle_xy_delta_mm"],
                        "heel_gap_mm": heel_gap * 1000.0,
                        "forefoot_gap_mm": fore_gap * 1000.0,
                        "tilt_gap_mm": abs(heel_gap - fore_gap) * 1000.0,
                        "steps": last["step"],
                        "actual_knee_displacement_mm": actual_knee,
                        "ankle_target_offset_mm": [xy_offset[0], xy_offset[1]],
                        "parent_candidate_id": parent_candidate_id,
                        "score": (violation, abs(heel_gap - fore_gap), last["angle_max_deg"], center_shift,
                                  abs(knee_offset)),
                        "scored": scored,
                        "feasible": scored["feasible"],
                        "hard_failure_reasons": scored["hard_failure_reasons"],
                        "physical_margin": scored["physical_margin"],
                        "plantar_residual_mm": scored["plantar_residual_mm"],
                        "motion_cost": scored["motion_cost"],
                        "visual_cost": scored["visual_cost"],
                        "stable_rank_key": scored["stable_rank_key"],
                        "candidate_id": cid,
                    })
    results.sort(key=lambda row: row["stable_rank_key"])
    kept, keys, per_offset = [], set(), {}
    for row in results:
        length_mm = STABLE_LEN_EQUIV_M * 1000.0
        key = (round(row["ankle_target_offset_mm"][0] / (STABLE_LEN_EQUIV_M * 1000.0)),
               round(row["ankle_target_offset_mm"][1] / (STABLE_LEN_EQUIV_M * 1000.0)),
               int(round(row["knee_hint_forward_m"] * 1000.0 / length_mm)),
               int(round(row["angle_deg"] / STABLE_ANGLE_EQUIV_DEG)),
               int(round(row["heel_gap_mm"] / length_mm)),
               int(round(row["forefoot_gap_mm"] / length_mm)))
        if key in keys:
            continue
        offset = (round(row["knee_hint_forward_m"], 6), tuple(row["ankle_target_offset_mm"]))
        if per_offset.get(offset, 0) >= 3:
            continue
        keys.add(key)
        per_offset[offset] = per_offset.get(offset, 0) + 1
        kept.append(row)
        if len(kept) >= 9:
            break
    kept.sort(key=lambda row: row["stable_rank_key"])
    info = {
        "reason": None,
        "theta_est_deg": math.degrees(theta_est),
        "horizontal_foot_length_m": d_xy,
        "lateral_axis": lateral.tolist(),
        "pitch_angles_deg": [round(math.degrees(a), 3) for a in angles],
        "target_gaps_mm": [value * 1000.0 for value in targets],
        "knee_hint_offsets_m": [float(value) for value in knee_forward_offsets],
        "ankle_xy_offsets_mm": [[float(x), float(y)] for x, y in offsets],
        "local_candidates_valid": len(results),
        "local_candidates_rejected": rejected_local,
    }
    return kept, info


def _small(body, decoder, geometry, pose, translation, measured, asset, lift, confident,
           *, edge_active):
    floor, _, valid, _, original, _ = measured
    gaps = floor.amin(dim=1)
    buried = (-0.003 <= gaps) & (gaps < -0.0001)
    fringe = (SYNTH_CONTACT_M < gaps) & (gaps <= 0.010) & confident
    use = (buried | (fringe if edge_active else False)) & ~lift
    if not bool(use.any()):
        return None
    goals = torch.where(use, torch.full_like(gaps,PLANT_GOAL_M), gaps)
    knee, ankle, frame = decoder.targets(pose[None], translation[None])
    original_ankle = ankle.clone()
    columns = [index for i, leg in enumerate(LEGS) if bool(use[i]) for index in leg]
    for _ in range(3):
        ankle[..., 2] += (goals - gaps)
        solved, reachable = decoder(pose[None], translation[None], ankle, frame, knee_hint=knee)
        if not bool(reachable[0, use].all()):
            return None
        candidate = pose.clone()
        candidate[columns] = solved[0, columns]
        sampled = geometry(candidate[None], translation[None])
        gaps = _support_minima(geometry, asset, sampled)[0][0].amin(dim=1)
    new = _measure(body,candidate,translation,geometry,asset)
    new_floor, new_seat, has_seat, whole_floor, new_stations, new_vertices = new
    lower_before = _lower_collisions(body, measured[-1], asset)
    lower_after = _lower_collisions(body, new_vertices, asset)
    xy_mm = ((new_stations[..., :2] - original[..., :2]).norm(dim=-1) * 1000)
    final_gaps = new_floor.amin(1)
    supported = ((final_gaps[use] >= PLANT_LOW_M) & (final_gaps[use] <= PLANT_HIGH_M)).all()
    retained = ((final_gaps[~use] - floor.amin(1)[~use]).abs() <= 0.0004).all()
    if not bool(supported & retained):
        return None
    if (float(xy_mm.max()) > 2.5 or whole_floor < min(-0.0001, measured[3]) - 1.e-6
            or any(n > lower_before.get(box, 0) for box, n in lower_after.items())
            or (valid and (not has_seat or (-0.0001 <= measured[1] <= 0.005
                                           and not (-0.0001 <= new_seat <= 0.005))))):
        return None
    return candidate, translation, {"changed_sides": [s for i,s in enumerate(SIDES) if bool(use[i])],
        "ankle_z_delta_mm": ((ankle - original_ankle)[0, :, 2] * 1000).tolist(),
        "station_xy_shift_mm": xy_mm.tolist(), "lower_cad_hits_before": lower_before,
        "lower_cad_hits_after": lower_after, "root_z_delta_mm": 0.}


def _small_dual(body, decoder, geometry, pose, translation, measured, asset, lift, planted, known,
                confident, intent_states, policy, *, edge_active, strict_window=False,
                angle_limit_deg=15.0, xy_limit_m=DUAL_XY_LIMIT_M, diagnostics_out=None,
                max_root_shift_m=0.0, return_candidates=False, max_candidates=1):
    floor, _, valid, whole_floor, stations, original_vertices = measured
    stable_lower = bool(policy is not None and getattr(policy, "stable_lower", False))
    use, _ = _dual_use_mask(floor, lift, planted, known, confident,
                            edge_active=edge_active, strict_window=strict_window)
    if not bool(use.any()):
        if diagnostics_out is not None:
            diagnostics_out.update({"dual_plantar": True, "reason": "no_side_selected"})
        return [] if return_candidates else None
    used = [i for i in range(2) if bool(use[i])]
    lower_before = _lower_collisions(body, original_vertices, asset)
    baseline_full_physics = assess_mesh(
        original_vertices.detach().cpu().numpy().astype(float), body.faces, asset, body.template)
    diagnostics = {"dual_plantar": True, "sides": {}, "stages": [],
                   "rejected_combinations": [], "valid_combinations": 0}
    if max_root_shift_m > 0:
        stages = [
            (0.0, (0.0,)),
            (float(max_root_shift_m), (0.0,)),
            (-float(max_root_shift_m), (0.0,)),
            (float(max_root_shift_m), (0.12, 0.20, 0.28)),
            (0.0, (0.12, 0.20, 0.28)),
            (-float(max_root_shift_m), (0.12, 0.20, 0.28)),
        ]
    else:
        stages = [(0.0, (0.0,))]
    up_native = decoder.to_chair[2]
    used_index = torch.tensor(used, dtype=torch.long, device=stations.device)
    collected = []
    for stage_index, (root_z_m, knee_offsets) in enumerate(stages):
        translation_new = translation + float(root_z_m) * up_native
        measured_root = measured if root_z_m == 0 else _measure(body, pose, translation_new, geometry, asset)
        floor_root, stations_root = measured_root[0], measured_root[4]
        stage_diag = {"root_z_mm": float(root_z_m) * 1000.0,
                      "knee_offsets_m": [float(v) for v in knee_offsets], "sides": {}}
        per_side = {}
        stage_ok = True
        for i in used:
            candidates, info = _dual_side_candidates(
                decoder, geometry, pose, translation_new, floor_root, stations_root, asset, i,
                intent_state=intent_states[i], angle_limit_deg=angle_limit_deg,
                max_pitch_deg=policy.max_pitch_deg, xy_limit_m=xy_limit_m,
                iterations=policy.max_ik_iterations, knee_forward_offsets=knee_offsets,
                stable_lower=stable_lower, root_shift_m=float(root_z_m))
            stage_diag["sides"][SIDES[i]] = {
                "intent": intent_states[i], "candidates": len(candidates),
                **{key: value for key, value in info.items() if key != "lateral_axis"},
            }
            if not candidates:
                stage_diag["reason"] = f"no_local_candidate_for_{SIDES[i]}"
                stage_ok = False
                break
            per_side[i] = candidates
        diagnostics["stages"].append(stage_diag)
        if not stage_ok:
            continue
        combinations = list(product(*[per_side[i][:6] for i in used]))

        def combo_key(combo):
            if stable_lower:
                keys = [row["stable_rank_key"] for row in combo]
                components = [row["scored"]["stable_components"] for row in combo]
                return (0,
                        max(c[0] for c in components), sum(c[1] for c in components),
                        max(c[2] for c in components), max(c[3] for c in components),
                        max(c[4] for c in components), max(c[5] for c in components),
                        max(c[6] for c in components), max(c[7] for c in components),
                        tuple(sorted(row["candidate_id"] for row in combo)))
            return (sum(row["score"][0] for row in combo),
                    sum(row["score"][1] for row in combo),
                    max(row["score"][2] for row in combo),
                    max(row["score"][3] for row in combo),
                    max(row["score"][4] for row in combo))

        combinations.sort(key=combo_key)
        max_combos = 36 if stable_lower else 30
        for combo in combinations[:max_combos]:
            candidate = pose.clone()
            for row in combo:
                i = row["side"]
                candidate[list(LEGS[i])] = row["pose"][list(LEGS[i])]
            new = _measure(body, candidate, translation_new, geometry, asset)
            new_floor, new_seat, has_seat, new_whole_floor, new_stations, new_vertices = new
            xy_mm = ((new_stations[..., :2] - stations[..., :2]).norm(dim=-1) * 1000)
            center_shift_mm = ((new_stations[used_index].mean(1)[:, :2]
                                - stations[used_index].mean(1)[:, :2]).norm(dim=-1) * 1000)
            lower_after = _lower_collisions(body, new_vertices, asset)
            reasons = []
            for i in used:
                gaps = new_floor[i]
                if intent_states[i] == "PLANTED":
                    if not bool(((gaps >= PLANT_LOW_M) & (gaps <= PLANT_HIGH_M)).all()):
                        reasons.append(f"planted_window_{SIDES[i]}")
                else:
                    minimum = float(gaps.amin())
                    if not (PLANT_LOW_M <= minimum <= PLANT_HIGH_M):
                        reasons.append(f"penetration_window_{SIDES[i]}")
            retained_delta = new_floor.amin(1)[~use] - floor.amin(1)[~use] - float(root_z_m)
            if not bool((retained_delta.abs() <= 0.0004).all()):
                reasons.append("changed_unused_foot")
            if float(center_shift_mm.max()) > xy_limit_m * 1000.0 + 1e-3:
                reasons.append("support_center_xy_shift")
            if new_whole_floor < min(-0.0001, whole_floor) - 1e-6:
                reasons.append("whole_floor")
            if any(n > lower_before.get(box, 0) for box, n in lower_after.items()):
                reasons.append("lower_collision")
            if valid and (not has_seat or (-0.0001 <= measured[1] <= 0.005
                                           and not (-0.0001 <= new_seat <= 0.005))):
                reasons.append("seat")
            if not reasons:
                candidate_physics = assess_mesh(
                    new_vertices.detach().cpu().numpy().astype(float), body.faces, asset, body.template)
                tolerance_mm = TRIANGLE_TOLERANCE_M * 1000.0
                prev_counts = baseline_full_physics["intersecting_triangles_by_component"]
                post_counts = candidate_physics["intersecting_triangles_by_component"]
                if any(count > 0 and not prev_counts.get(component, 0)
                       for component, count in post_counts.items()):
                    reasons.append("full_cad_new_intersection")
                if set(candidate_physics["components_enclosed_by_human_mesh"]) - set(
                        baseline_full_physics["components_enclosed_by_human_mesh"]):
                    reasons.append("full_cad_new_enclosure")
                if candidate_physics["ground_penetration_mm"] > max(
                        tolerance_mm, baseline_full_physics["ground_penetration_mm"]) + 1e-5:
                    reasons.append("full_ground_penetration")
                prev_depth = baseline_full_physics["sampled_penetration_mm_by_component"]
                post_depth = candidate_physics["sampled_penetration_mm_by_component"]
                if any(depth > max(tolerance_mm, prev_depth.get(component, 0.0)) + 1e-5
                       for component, depth in post_depth.items()):
                    reasons.append("full_cad_containment")
                prev_seat = [gap for gap in baseline_full_physics["seat_gap_mm"].values()
                             if gap is not None]
                post_seat = [gap for gap in candidate_physics["seat_gap_mm"].values()
                             if gap is not None]
                if prev_seat and post_seat and -0.1 <= min(prev_seat) <= 5.0 and not (
                        -0.1 <= min(post_seat) <= 5.0):
                    reasons.append("full_seat_window")
            if reasons:
                diagnostics["rejected_combinations"].append({
                    "root_z_mm": float(root_z_m) * 1000.0,
                    "knee_offsets_m": [row.get("knee_hint_forward_m", 0.0) for row in combo],
                    "reasons": reasons,
                    "foot_region_gap_mm": (new_floor * 1000).tolist(),
                    "seat_mm": float(new_seat) * 1000.0 if has_seat else None,
                    "center_shift_mm": center_shift_mm.tolist(),
                    "lower_collisions": lower_after,
                })
                continue
            diagnostics["valid_combinations"] += 1
            result_details = {
                "changed_sides": [SIDES[row["side"]] for row in combo],
                "dual_plantar": True,
                "selected_theta_deg": {SIDES[row["side"]]: row["angle_deg"] for row in combo},
                "selected_knee_hint_forward_m": {
                    SIDES[row["side"]]: row.get("knee_hint_forward_m", 0.0) for row in combo},
                "selected_target_gaps_mm": {SIDES[row["side"]]: row["target_gap_mm"] for row in combo},
                "selected_candidate_ids": {SIDES[row["side"]]: row["candidate_id"] for row in combo},
                "selected_stable_rank_keys": {
                    SIDES[row["side"]]: list(row["stable_rank_key"]) for row in combo},
                "ankle_z_delta_mm": [sum(row["ankle_z_delta_mm"] for row in combo if row["side"] == i)
                                     for i in range(2)],
                "ankle_xy_delta_mm": [sum(row.get("ankle_xy_delta_mm", 0.0) for row in combo if row["side"] == i)
                                      for i in range(2)],
                "ankle_pitch_deg": {SIDES[row["side"]]: row["angle_deg"] for row in combo},
                "support_center_xy_shift_mm": center_shift_mm.tolist(),
                "station_xy_shift_mm": xy_mm.tolist(),
                "lower_cad_hits_before": lower_before,
                "lower_cad_hits_after": lower_after,
                "root_z_delta_mm": float(root_z_m) * 1000.0,
                "plantar_search": diagnostics,
                "stage_index": stage_index,
                "combo_key": (list(combo_key(combo)[:9])
                              if stable_lower else list(combo_key(combo))),
            }
            if not return_candidates:
                if diagnostics_out is not None:
                    diagnostics_out.update(diagnostics)
                return candidate, translation_new, result_details
            if _beam_candidate_distinct(candidate, translation_new, result_details, collected):
                collected.append((candidate, translation_new, result_details))
                if len(collected) >= max_candidates:
                    break
        if return_candidates and len(collected) >= max_candidates:
            break
    if return_candidates:
        if diagnostics_out is not None:
            diagnostics_out.update(diagnostics)
        return collected
    diagnostics["reason"] = "no_combination_passed_full_guard"
    if diagnostics_out is not None:
        diagnostics_out.update(diagnostics)
    return None


def _seat_aware_root_levels(max_root_m):
    values = (0.0, 0.5 * max_root_m, -0.5 * max_root_m, max_root_m, -max_root_m)
    return list(dict.fromkeys(round(float(v), 7) for v in values))


def seat_aware_precheck_reasons(new_floor, original_floor, intent_states, use,
                                root_z_m, measured_seat, new_seat, has_seat, seat_valid,
                                lower_before, lower_after, center_shift_mm,
                                whole_floor, new_whole_floor):
    """Precheck reasons for a seat-aware lower candidate (same SMALL guards)."""
    reasons = []
    for i in range(2):
        if not bool(use[i]):
            continue
        gaps = new_floor[i]
        if intent_states[i] == "PLANTED":
            if not bool(((gaps >= PLANT_LOW_M) & (gaps <= PLANT_HIGH_M)).all()):
                reasons.append(f"planted_window_{SIDES[i]}")
        elif intent_states[i] == "LIFTED":
            if not bool((gaps.amin() >= LIFT_GAP_M).all()):
                reasons.append(f"lifted_window_{SIDES[i]}")
        else:
            minimum = float(gaps.amin())
            if not (PLANT_LOW_M <= minimum <= PLANT_HIGH_M):
                reasons.append(f"penetration_window_{SIDES[i]}")
    retained_delta = new_floor.amin(1)[~use] - original_floor.amin(1)[~use] - float(root_z_m)
    if not bool((retained_delta.abs() <= 0.0004).all()):
        reasons.append("changed_unused_foot")
    if float(center_shift_mm.max()) > DUAL_XY_LIMIT_M * 1000.0 + 1e-3:
        reasons.append("support_center_xy_shift")
    if new_whole_floor < min(-0.0001, whole_floor) - 1e-6:
        reasons.append("whole_floor")
    if any(n > lower_before.get(box, 0) for box, n in lower_after.items()):
        reasons.append("lower_collision")
    if seat_valid and (not has_seat or (
            -0.0001 <= measured_seat <= 0.005
            and not (-0.0001 <= new_seat <= 0.005))):
        reasons.append("seat")
    return reasons


def _seat_aware_dual(body, decoder, geometry, pose, translation, measured, asset, lift,
                     planted, known, confident, intent_states, policy, *,
                     diagnostics_out=None, max_candidates=1):
    """Bounded seat/foot joint search with geometrically conditioned stages.

    Phase 1 varies root height (including interior levels) with a fixed knee hint;
    phase 2 only runs after phase-1 rejection, using a feedback root estimate,
    finite bilateral knee hints and finite ankle horizontal target offsets.  The
    independent physical guard from SMALL remains authoritative.
    """
    floor, _, valid, whole_floor, stations, original_vertices = measured
    recovery = bool(getattr(policy, "seat_recovery_mode", False))
    max_root_m = (float(getattr(policy, "seat_recovery_root_mm", 6.0)) * 0.001
                  if recovery else 0.002)
    use, _ = _dual_use_mask(floor, lift, planted, known, confident,
                            edge_active=True, strict_window=False)
    diagnostics = {
        "dual_plantar": True, "seat_aware": True, "recovery_mode": recovery,
        "max_root_mm": max_root_m * 1000.0, "sides": {}, "stages": [],
        "rejected_combinations": [], "valid_combinations": 0, "phase": 1,
        "body_self_intersection_status": "not_evaluated_in_lower_stage_independent_scorer_only",
    }
    if not bool(use.any()):
        diagnostics["reason"] = "no_side_selected"
        if diagnostics_out is not None:
            diagnostics_out.update(diagnostics)
        return []
    used = [i for i in range(2) if bool(use[i])]
    lower_before = _lower_collisions(body, original_vertices, asset)
    baseline_full_physics = assess_mesh(
        original_vertices.detach().cpu().numpy().astype(float), body.faces, asset, body.template)
    up_native = decoder.to_chair[2]
    used_index = torch.tensor(used, dtype=torch.long, device=stations.device)
    valid_rows = []
    rejected_records = []
    stage_count = 0

    def evaluate_stage(root_z_m, knee_offsets, xy_offsets, stage_label, phase):
        nonlocal stage_count
        stage_count += 1
        translation_new = translation + float(root_z_m) * up_native
        measured_root = (measured if abs(float(root_z_m)) < 1e-12 else
                         _measure(body, pose, translation_new, geometry, asset))
        floor_root, stations_root = measured_root[0], measured_root[4]
        stage_diag = {
            "stage_index": stage_count, "phase": phase, "label": stage_label,
            "root_z_mm": float(root_z_m) * 1000.0,
            "knee_offsets_m": [float(v) for v in knee_offsets],
            "ankle_xy_offsets_mm": [[float(x), float(y)] for x, y in xy_offsets],
            "sides": {},
        }
        per_side = {}
        for i in used:
            candidates, info = _dual_side_candidates_seat(
                decoder, geometry, pose, translation_new, floor_root, stations_root, asset, i,
                intent_state=intent_states[i], max_pitch_deg=policy.max_pitch_deg,
                iterations=policy.max_ik_iterations, knee_forward_offsets=knee_offsets,
                ankle_xy_offsets_m=xy_offsets, root_shift_m=float(root_z_m),
                parent_candidate_id=f"{stage_label}:r{float(root_z_m) * 1000.0:.2f}")
            stage_diag["sides"][SIDES[i]] = {
                "intent": intent_states[i], "candidates": len(candidates),
                **{k: v for k, v in info.items() if k != "lateral_axis"},
            }
            if not candidates:
                stage_diag["reason"] = f"no_local_candidate_for_{SIDES[i]}"
                return
            per_side[i] = candidates[:6]
        if len(per_side) != len(used):
            return
        combos = list(product(*[per_side[i] for i in used]))
        def combo_key(combo):
            components = [row["scored"]["stable_components"] for row in combo]
            return (max(c[0] for c in components), sum(c[1] for c in components),
                    max(c[2] for c in components), max(c[3] for c in components),
                    max(c[4] for c in components), max(c[5] for c in components),
                    max(c[6] for c in components), max(c[7] for c in components),
                    tuple(sorted(row["candidate_id"] for row in combo)))
        combos.sort(key=combo_key)
        for combo in combos[:24]:
            candidate = pose.clone()
            for row in combo:
                i = row["side"]
                candidate[list(LEGS[i])] = row["pose"][list(LEGS[i])]
            new = _measure(body, candidate, translation_new, geometry, asset)
            new_floor, new_seat, has_seat, new_whole_floor, new_stations, new_vertices = new
            xy_mm = ((new_stations[..., :2] - stations[..., :2]).norm(dim=-1) * 1000.0)
            center_shift_mm = ((new_stations[used_index].mean(1)[:, :2]
                                - stations[used_index].mean(1)[:, :2]).norm(dim=-1) * 1000.0)
            lower_after = _lower_collisions(body, new_vertices, asset)
            reasons = seat_aware_precheck_reasons(
                new_floor, floor, intent_states, use, float(root_z_m),
                float(measured[1]), float(new_seat), bool(has_seat), bool(valid),
                lower_before, lower_after, center_shift_mm, float(whole_floor),
                float(new_whole_floor))
            if not reasons:
                candidate_physics = assess_mesh(
                    new_vertices.detach().cpu().numpy().astype(float), body.faces, asset, body.template)
                tolerance_mm = TRIANGLE_TOLERANCE_M * 1000.0
                prev_counts = baseline_full_physics["intersecting_triangles_by_component"]
                post_counts = candidate_physics["intersecting_triangles_by_component"]
                if any(count > 0 and not prev_counts.get(component, 0)
                       for component, count in post_counts.items()):
                    reasons.append("full_cad_new_intersection")
                if set(candidate_physics["components_enclosed_by_human_mesh"]) - set(
                        baseline_full_physics["components_enclosed_by_human_mesh"]):
                    reasons.append("full_cad_new_enclosure")
                if candidate_physics["ground_penetration_mm"] > max(
                        tolerance_mm, baseline_full_physics["ground_penetration_mm"]) + 1e-5:
                    reasons.append("full_ground_penetration")
                prev_depth = baseline_full_physics["sampled_penetration_mm_by_component"]
                post_depth = candidate_physics["sampled_penetration_mm_by_component"]
                if any(depth > max(tolerance_mm, prev_depth.get(component, 0.0)) + 1e-5
                       for component, depth in post_depth.items()):
                    reasons.append("full_cad_containment")
                prev_seat = [gap for gap in baseline_full_physics["seat_gap_mm"].values()
                             if gap is not None]
                post_seat = [gap for gap in candidate_physics["seat_gap_mm"].values()
                             if gap is not None]
                if prev_seat and post_seat and -0.1 <= min(prev_seat) <= 5.0 and not (
                        -0.1 <= min(post_seat) <= 5.0):
                    reasons.append("full_seat_window")
            seat_gap_mm = float(new_seat) * 1000.0 if has_seat else None
            joint_change = float(_joint_changes_deg(pose, candidate).max())
            ground_penetration_mm = max(0.0, float(-new_floor.amin()) * 1000.0)
            combo_id = (f"seat_aware:{'recovery' if recovery else 'small'}:"
                        f"{stage_label}:{'+'.join(row['candidate_id'] for row in combo)}")
            if reasons:
                rejected_record = {
                    "candidate_id": combo_id,
                    "root_z_mm": float(root_z_m) * 1000.0,
                    "reasons": list(reasons),
                    "seat_mm": seat_gap_mm, "seat_valid": bool(has_seat),
                    "foot_region_gap_mm": (new_floor * 1000).tolist(),
                    "ground_penetration_mm": ground_penetration_mm,
                    "lower_collisions": lower_after,
                    "joint_change_deg": joint_change,
                    "center_shift_mm": center_shift_mm.tolist(),
                    "selected_candidate_ids": {SIDES[row["side"]]: row["candidate_id"] for row in combo},
                    "stage_label": stage_label,
                }
                rejected_records.append(rejected_record)
                if len(diagnostics["rejected_combinations"]) < 200:
                    diagnostics["rejected_combinations"].append(rejected_record)
                continue
            per_side_fields = {}
            for row in combo:
                idx = int(row["side"])
                per_side_fields[SIDES[idx]] = {
                    "knee_hint_offset_mm": float(row.get("knee_hint_forward_m", 0.0)) * 1000.0,
                    "actual_knee_displacement_mm": float(row.get("actual_knee_displacement_mm", 0.0)),
                    "ankle_xy_target_offset_mm": row.get("ankle_target_offset_mm", [0.0, 0.0]),
                    "ankle_xy_delta_mm": float(row.get("ankle_xy_delta_mm", 0.0)),
                    "foot_pitch_delta_deg": float(row.get("angle_deg", 0.0)),
                    "heel_gap_mm": float(row.get("heel_gap_mm", 0.0)),
                    "forefoot_gap_mm": float(row.get("forefoot_gap_mm", 0.0)),
                    "visual_cost": float(row.get("visual_cost", 0.0)),
                    "physical_margin": float(row.get("physical_margin", 0.0)),
                    "candidate_id": row.get("candidate_id"),
                    "parent_candidate_id": row.get("parent_candidate_id"),
                }
            cid = (f"seat_aware:{'recovery' if recovery else 'small'}:"
                   f"{stage_label}:{'+'.join(row['candidate_id'] for row in combo)}")
            seat_violation_m = (max(0.0, -0.0001 - float(new_seat), float(new_seat) - 0.005)
                                if has_seat else 1.0)
            stable_key = (
                combo_key(combo),
                int(round(seat_violation_m / STABLE_LEN_EQUIV_M)),
                int(round(ground_penetration_mm / (STABLE_LEN_EQUIV_M * 1000.0))),
                cid,
            )
            detail = {
                "seat_aware": True, "recovery_mode": recovery,
                "mode_hint": "seat_aware_recovery" if recovery else "seat_aware_small",
                "selected_sides": [SIDES[row["side"]] for row in combo],
                "changed_sides": [SIDES[row["side"]] for row in combo],
                "selected_candidate_ids": {SIDES[row["side"]]: row["candidate_id"] for row in combo},
                "selected_stable_rank_keys": {SIDES[row["side"]]: list(row["stable_rank_key"])
                                              for row in combo},
                "selected_target_gaps_mm": {SIDES[row["side"]]: row["target_gap_mm"] for row in combo},
                "selected_theta_deg": {SIDES[row["side"]]: row["angle_deg"] for row in combo},
                "selected_knee_hint_forward_m": {
                    SIDES[row["side"]]: row.get("knee_hint_forward_m", 0.0) for row in combo},
                "parent_candidate_id": combo[0].get("parent_candidate_id"),
                "root_z_delta_mm": float(root_z_m) * 1000.0,
                "knee_hint_offset_mm": {k: v["knee_hint_offset_mm"] for k, v in per_side_fields.items()},
                "actual_knee_displacement_mm": {
                    k: v["actual_knee_displacement_mm"] for k, v in per_side_fields.items()},
                "ankle_xy_delta_mm": {k: v["ankle_xy_delta_mm"] for k, v in per_side_fields.items()},
                "ankle_xy_target_offset_mm": {
                    k: v["ankle_xy_target_offset_mm"] for k, v in per_side_fields.items()},
                "foot_pitch_delta_deg": {
                    k: v["foot_pitch_delta_deg"] for k, v in per_side_fields.items()},
                "heel_gap_mm": {k: v["heel_gap_mm"] for k, v in per_side_fields.items()},
                "forefoot_gap_mm": {k: v["forefoot_gap_mm"] for k, v in per_side_fields.items()},
                "seat_gap_mm": seat_gap_mm, "seat_valid": bool(has_seat),
                "ground_penetration_mm": ground_penetration_mm,
                "lower_collision_by_component": lower_after,
                "body_self_intersection": None,
                "body_self_intersection_status": diagnostics["body_self_intersection_status"],
                "joint_change_deg": joint_change,
                "visual_cost": {k: v["visual_cost"] for k, v in per_side_fields.items()},
                "physical_margin": {k: v["physical_margin"] for k, v in per_side_fields.items()},
                "feasible": True, "rejection_reasons": [],
                "stable_rank_key": stable_key,
                "selected": False,
                "candidate_id": cid,
                "support_center_xy_shift_mm": center_shift_mm.tolist(),
                "station_xy_shift_mm": xy_mm.tolist(),
                "lower_cad_hits_before": lower_before,
                "lower_cad_hits_after": lower_after,
                "plantar_search": None,
                "stage_index": stage_count, "combo_key": list(combo_key(combo)),
                "ankle_z_delta_mm": [sum(row["ankle_z_delta_mm"] for row in combo
                                         if row["side"] == i) for i in range(2)],
                "ankle_pitch_deg": {SIDES[row["side"]]: row["angle_deg"] for row in combo},
            }
            detail["plantar_search"] = diagnostics
            valid_rows.append((candidate, translation_new, detail, stable_key))
            diagnostics["valid_combinations"] += 1
        # end combos
        diagnostics["stages"].append(stage_diag)
        return

    roots = _seat_aware_root_levels(max_root_m)
    for root in roots:
        evaluate_stage(root, (0.0,), ((0.0, 0.0),),
                       f"phase1:r{root * 1000.0:.2f}:k0", 1)
    if not valid_rows:
        diagnostics["phase"] = 2
        feedback = None
        candidates_rej = [r for r in rejected_records if r.get("seat_mm") is not None]
        if candidates_rej:
            best_rej = min(rejected_records,
                           key=lambda r: (len(r.get("reasons", [])),
                                          abs(r.get("seat_mm") or 999.0),
                                          r.get("root_z_mm", 0.0),
                                          r.get("candidate_id", "")))
            root_candidate = float(best_rej.get("root_z_mm", 0.0)) * 0.001
            seat_gap = float(best_rej.get("seat_mm")) * 0.001
            feedback = max(-max_root_m, min(max_root_m,
                                             root_candidate + (0.0015 - seat_gap)))
        feedback = round(feedback, 7) if feedback is not None else None
        phase2_roots = [feedback, max_root_m, -max_root_m] if recovery else [feedback, 0.0, max_root_m, -max_root_m]
        phase2_roots = list(dict.fromkeys(v for v in phase2_roots if v is not None))
        for root in phase2_roots:
            for knee in (0.15, -0.15):
                evaluate_stage(root, (knee,), ((0.0, 0.0),),
                               f"phase2:r{root * 1000.0:.2f}:k{knee:.2f}", 2)
        if feedback is not None and recovery:
            for xy in ((0.002, 0.0), (-0.002, 0.0), (0.0, 0.002), (0.0, -0.002)):
                evaluate_stage(feedback, (0.0,), (xy,),
                               f"phase2:r{feedback * 1000.0:.2f}:k0:xy{xy[0] * 1000.0:.1f}_{xy[1] * 1000.0:.1f}",
                               2)
    if not valid_rows:
        diagnostics["reason"] = "no_combination_passed_full_guard"
        if diagnostics_out is not None:
            diagnostics_out.update(diagnostics)
        return []
    valid_rows.sort(key=lambda item: (item[3][0][0], item[3][0][1], item[3][0][2],
                                      item[3][0][3], item[3][0][4], item[3][0][5],
                                      item[3][0][6], item[3][0][7], item[3][0][8],
                                      item[3][1], item[3][2], item[3][3]))
    output = []
    for q, t, detail, _ in valid_rows:
        if not _beam_candidate_distinct(q, t, detail, [item[:3] for item in output]):
            continue
        detail["selected"] = len(output) == 0
        output.append((q, t, detail))
        if len(output) >= max(1, int(max_candidates)):
            break
    if diagnostics_out is not None:
        diagnostics_out.update(diagnostics)
    return output


def _large_trial(decoder, geometry, pose, translation, asset, roots, wanted, ankle, frame, goal_z):
    n = len(roots)
    seq = pose.expand(n, -1, -1)
    trans = translation + roots[:,None] * decoder.to_chair[2]
    local = ankle.expand(n, -1, -1).clone()
    frame = frame.expand(n, -1, -1, -1)
    for i in range(4):
        solved, reachable = decoder(seq, trans, local, frame)
        surface = geometry(solved, trans)
        floor, seat, valid = _support_minima(geometry, asset, surface)
        stations = _stations(geometry, surface)
        minima = floor.amin(dim=2)
        if i < 3:
            correction = wanted[None] - stations.mean(dim=2)
            correction[..., 2] = goal_z - minima
            local += correction
    return solved, trans, reachable, seat, valid, minima, stations, floor


def _large(model, decoder, geometry, pose, translation, measured, asset, lift, diag, max_root_m,
           *, preserve_ankle_frame=False, timings=None, policy=None,
           collect_candidates=False, max_candidates=1):
    policy = LEGACY if policy is None else resolve_policy(policy)
    stable_lower = bool(getattr(policy, "stable_lower", False))
    body = model.body
    initial_gaps = measured[0].amin(dim=1)
    target_data = diag.get("target", {}).get("stations")
    _, origin, origin_frame = decoder.targets(pose[None], translation[None])
    # The same foot-station XY entering Unified v1 is the centre observation.
    # A retained raised foot keeps its previous station world yaw and pitch.
    visual_stations = measured[4].clone() if target_data is None else target_data[0].reshape(2,2,3).clone()
    if not bool(torch.isfinite(visual_stations).all()):
        return None
    visual_stations[~lift, :, 2] = float(asset["floor_z"]) + 0.002
    target_center = visual_stations.mean(dim=1)
    floor = pose.new_tensor([asset["floor_z"]])
    if preserve_ankle_frame:
        ankle, frame = origin, origin_frame
    else:
        ankle, frame = model.regress.backbone.transfer(visual_stations[None], floor)
        ankle[:, lift] = origin[:, lift]
        frame[:, lift] = origin_frame[:, lift]
    target_z = torch.where(lift, initial_gaps, torch.full_like(initial_gaps,PLANT_GOAL_M))

    milliseconds = timings if timings is not None else {}
    coarse_begin = perf_counter()
    coarse = pose.new_tensor(np.linspace(-max_root_m,max_root_m,25))
    first = _large_trial(decoder,geometry,pose,translation,asset,coarse,target_center,ankle,frame,target_z)
    planted_mask = (~lift)
    dual = bool(policy.dual_plantar)
    def rank(values, nodes):
        _, _, reachable, seat, valid, minimum, stations, floors = values
        if dual:
            quality = plantar_quality(floors, lift, planted_mask, torch.ones_like(lift))
            foot_violation = torch.where(lift, quality["lift_violation_m"], quality["planted_violation_m"]).amax(dim=1)
        else:
            planted_violation = ((PLANT_LOW_M - minimum).relu() + (minimum - PLANT_HIGH_M).relu())
            lifted_violation = ((minimum - initial_gaps).abs() - 0.002).relu()
            foot_violation = torch.where(lift,lifted_violation,planted_violation).amax(dim=1)
        seat_violation = (SEAT_LOW_M - seat).relu() + (seat - SEAT_HIGH_M).relu()
        xy = (stations.mean(dim=2)[..., :2] - target_center[None, :, :2]).norm(dim=-1).amax(dim=1)
        if stable_lower:
            key = [(not ok,
                    int(round(float(max(gap, 0.0)) / STABLE_LEN_EQUIV_M)),
                    int(round(float(drift) / STABLE_LEN_EQUIV_M)),
                    int(round(float(abs(node)) / STABLE_LEN_EQUIV_M)),
                    round(float(node), 3))
                   for ok, gap, drift, node in zip(
                       (valid & reachable.all(dim=1)).tolist(),
                       torch.maximum(foot_violation, seat_violation).tolist(),
                       xy.tolist(), nodes.tolist(), strict=True)]
        else:
            key = [(not ok, round(gap,6), round(drift,6), abs(node)) for ok,gap,drift,node in zip(
                (valid & reachable.all(dim=1)).tolist(), torch.maximum(foot_violation,seat_violation).tolist(),
                xy.tolist(), nodes.tolist(), strict=True)]
        return sorted(range(len(nodes)), key=key.__getitem__)

    milliseconds["coarse_ms"] = (perf_counter() - coarse_begin) * 1000.
    local_begin = perf_counter()
    around = torch.cat([coarse[i] + pose.new_tensor(np.arange(-9,10) * .001)
                        for i in rank(first,coarse)[:3]])
    local = around.clamp(-max_root_m,max_root_m).unique(sorted=True)
    local = local[~torch.isin(local,coarse)]
    extra = (_large_trial(decoder,geometry,pose,translation,asset,local,target_center,ankle,frame,target_z)
             if local.numel() else tuple(values[:0] for values in first))
    roots, ordering = torch.cat([coarse,local]).sort()
    estimates = tuple(torch.cat([a,b],dim=0)[ordering] for a,b in zip(first,extra,strict=True))
    milliseconds["local_ms"] = (perf_counter() - local_begin) * 1000.
    exact_begin = perf_counter()
    poses, translations, reachable, seats, valid, minima, stations, floors = estimates

    def accepted_candidate(i, use_dual):
        if use_dual:
            quality = plantar_quality(floors[i], lift, planted_mask, torch.ones_like(lift))
            support = bool((~quality["planted_pass"][~lift]).any() == False)
            raise_ok = bool(quality["lift_pass"][lift].all()) if bool(lift.any()) else True
            if bool(lift.any()):
                raised = (floors[i, lift].amin(1) - initial_gaps[lift]).abs() <= 0.002
                raise_ok = bool(raised.all())
            support = support and raise_ok
        else:
            support = bool(((minima[i, ~lift] >= PLANT_LOW_M) & (minima[i, ~lift] <= PLANT_HIGH_M)).all())
            raises = bool(((minima[i, lift] - initial_gaps[lift]).abs() <= 0.002).all())
            support = support and raises
        if not bool(valid[i] & reachable[i].all()) or not support:
            return None
        if not bool(-0.0001 <= seats[i] <= 0.005):
            return None
        return poses[i], translations[i]

    selected = None
    accepted_primaries = []
    for i in rank(estimates, roots):
        picked = accepted_candidate(i, dual)
        if picked is None:
            continue
        candidate, trans = picked
        checked = _measure(body, candidate, trans, geometry, asset)
        lower_hits = _lower_collisions(body, checked[-1], asset)
        xy_error = (stations[i].mean(dim=1)[..., :2] - target_center[..., :2]).norm(dim=-1) * 1000
        if not lower_hits and checked[3] >= -0.0001 and float(xy_error.max()) <= 8.:
            details = dict(root_z_delta_mm=float(roots[i] * 1000),
                station_midpoint_xy_residual_mm=xy_error.tolist(), lower_cad_hits_after=lower_hits,
                seat_nominal_target_mm=[SEAT_LOW_M * 1000,SEAT_HIGH_M * 1000],
                seat_target_hit=bool(SEAT_LOW_M <= checked[1] <= SEAT_HIGH_M),
                root_candidates=len(roots), kept_lifted_foot=list(bool(x) for x in lift))
            if not collect_candidates:
                milliseconds["exact_ms"] = (perf_counter() - exact_begin) * 1000.
                selected = (candidate, trans, details)
                break
            accepted_primaries.append((candidate, trans, details))
            if len(accepted_primaries) >= max_candidates:
                break
    if collect_candidates:
        milliseconds["exact_ms"] = (perf_counter() - exact_begin) * 1000.
        collected = []
        if accepted_primaries:
            primary_q, primary_t, primary_details = accepted_primaries[0]
            secondary_candidates = []
            if dual:
                after_large = _measure(body, primary_q, primary_t, geometry, asset)
                known = torch.ones(2, dtype=torch.bool, device=pose.device)
                planted = (~lift)
                intents = ["LIFTED" if bool(lift[i]) else "PLANTED" for i in range(2)]
                confident = torch.ones(2, dtype=torch.bool, device=pose.device)
                secondary = _small_dual(body, decoder, geometry, primary_q, primary_t, after_large, asset,
                                        lift, planted, known, confident, intents, policy,
                                        edge_active=True, strict_window=True, angle_limit_deg=15.0,
                                        xy_limit_m=0.008, return_candidates=True,
                                        max_candidates=max_candidates)
                if secondary:
                    for q2, t2, d2 in secondary:
                        det = dict(primary_details)
                        det["plantar_secondary"] = d2
                        det["parent_root_z_delta_mm"] = primary_details.get("root_z_delta_mm")
                        secondary_candidates.append((q2, t2, det))
            primary_list = [(primary_q, primary_t, primary_details)]
            for cand in secondary_candidates + primary_list + accepted_primaries[1:]:
                q, t, det = cand
                if _beam_candidate_distinct(q, t, det, collected):
                    collected.append(cand)
                    if len(collected) >= max_candidates:
                        break
        return collected
    if selected is not None and dual:
        # One bounded local plantar secondary pass on the large-mode result.
        candidate_q, candidate_t, details = selected
        after_large = _measure(body, candidate_q, candidate_t, geometry, asset)
        known = torch.ones(2, dtype=torch.bool, device=pose.device)
        planted = (~lift)
        intents = ["LIFTED" if bool(lift[i]) else "PLANTED" for i in range(2)]
        confident = torch.ones(2, dtype=torch.bool, device=pose.device)
        secondary = _small_dual(body, decoder, geometry, candidate_q, candidate_t, after_large, asset,
                                lift, planted, known, confident, intents, policy,
                                edge_active=True, strict_window=True, angle_limit_deg=15.0,
                                xy_limit_m=0.008)
        if secondary is not None:
            q2, t2, d2 = secondary
            assert torch.equal(t2, candidate_t)
            details["plantar_secondary"] = d2
            candidate_q, candidate_t = q2, t2
        selected = (candidate_q, candidate_t, details)
    if selected is None:
        milliseconds["exact_ms"] = (perf_counter() - exact_begin) * 1000.
    return selected


def _compound(model, decoder, geometry, pose, translation, measured, asset, lift, timings, policy=None):
    policy = LEGACY if policy is None else resolve_policy(policy)
    floors, seat, valid, _, stations, vertices = measured
    gaps = floors.amin(dim=1)
    buried = (-0.003 <= gaps) & (gaps < -0.0001)
    # This branch must repair both local violations in one result. An already
    # physically valid seat or a deeper failure stays on the existing path.
    seat_fails = valid and -0.002 <= seat < -0.0001
    if not (seat_fails and bool((buried & ~lift).any())):
        return None
    movement = {"target": {"stations": stations.reshape(1,4,3)}}
    improved = _large(model,decoder,geometry,pose,translation,measured,asset,lift,movement,0.002,
                      preserve_ankle_frame=True,timings=timings, policy=policy)
    if improved is None:
        return None
    q,t,details = improved
    after = _measure(model.body,q,t,geometry,asset)
    shifted_mm = (after[4][..., :2] - stations[..., :2]).norm(dim=-1) * 1000.
    change_on_lift = (after[0].amin(dim=1)[lift] - gaps[lift]).abs()
    if float(shifted_mm.max()) > 2.5 or bool((change_on_lift > 0.0004).any()):
        return None
    details["station_xy_shift_mm"] = shifted_mm.tolist()
    details["lower_cad_hits_before"] = _lower_collisions(model.body,vertices,asset)
    details["changed_sides"] = [side for side in SIDES]
    return q,t,details


@torch.inference_mode()
def _refine_lower_beam_impl(model, result, asset, evidence, *, allow_large=True, policy=None,
                            max_candidates=1):
    policy = resolve_policy(policy)
    pose, trans = result["pose"], result["translation"]
    body = model.body
    geometry = model.regress.backbone.regions
    decoder = model.regress.backbone.decoder
    measured_since = perf_counter()
    prior = _measure(body, pose, trans, geometry, asset, vertices=result.get("vertices"))
    timings = {"initial_measurement_ms": (perf_counter() - measured_since) * 1000.}
    gaps = prior[0].amin(dim=1)
    diag = result.get("trace", {}).get("diagnostic", {})
    probs = diag.get("plantar", {}).get("planted_probability")
    probabilities = None if probs is None else probs[0]
    components = _intent_components(gaps, evidence, asset, probabilities)
    lift, confident, enough, vis_heights = (components["lift"], components["confident_ground"],
                                            components["enough"], components["relative"])
    intent_details = _classify_intent(components, gaps)
    intent_states = [row["state"] for row in intent_details]
    planted = torch.tensor([state == "PLANTED" for state in intent_states], dtype=torch.bool, device=pose.device)
    known = components["enough"] | components["prob_ground"] | lift
    seat_correction = diag.get("seat_feedback", {}).get("root_delta_m")
    saturated = seat_correction is not None and float(seat_correction[0]) >= 0.0099
    seat_penetrated = prior[2] and float(prior[1]) < -0.0001
    bilateral_float = bool((gaps > FLOATING_M).all() & ~lift.any())
    seat_or_float = bool(seat_penetrated and saturated or bilateral_float)
    large_trigger = allow_large and prior[2] and seat_or_float and bool(enough.all())
    base_trace = dict(mode="unchanged", before=_summary(prior), after=_summary(prior),
        protecting_lift=lift.tolist(), confident_ground=confident.tolist(),
        visual_station_min_gap_mm=(vis_heights * 1000).tolist(), seat_feedback_saturated=saturated,
        timing=timings, large_trigger=large_trigger,
        large_reason=dict(saturated_seat=bool(seat_penetrated and saturated),
                          bilateral_float_no_lift=bilateral_float),
        solver_policy=policy.to_dict(), foot_intent=intent_details,
        plantar_before=_plantar_report(prior[0], lift, planted, known, intent_details),
        plantar_after=_plantar_report(prior[0], lift, planted, known, intent_details))
    if getattr(model, "skip_lower", False):
        return [], base_trace
    raw_items = []
    generated_hint = 0
    mode = "seated_root_and_legs"
    if large_trigger:
        got = _large(model, decoder, geometry, pose, trans, prior, asset, lift, diag, ROOT_LIMIT_M,
                     timings=timings, policy=policy, collect_candidates=(max_candidates > 1),
                     max_candidates=max_candidates)
        if got:
            items = got if isinstance(got, list) else [got]
            for q, t, details in items:
                raw_items.append((q, t, dict(details), mode))
            generated_hint = len(raw_items)
    if not raw_items and not large_trigger:
        compound_ms = {}
        compound = _compound(model, decoder, geometry, pose, trans, prior, asset, lift, compound_ms,
                             policy=policy)
        if compound_ms:
            timings["compound"] = compound_ms
        if compound is not None:
            raw_items.append((compound[0], compound[1], dict(compound[2]), "small_seat_plantar"))
        else:
            if policy.dual_plantar:
                dual_diag = {}
                dual = _small_dual(body, decoder, geometry, pose, trans, prior, asset, lift, planted,
                                   known, confident, intent_states, policy, edge_active=True,
                                   diagnostics_out=dual_diag, max_root_shift_m=0.002,
                                   return_candidates=(max_candidates > 1),
                                   max_candidates=max_candidates)
                if dual:
                    items = dual if isinstance(dual, list) else [dual]
                    for q, t, details in items:
                        raw_items.append((q, t, dict(details), "small_plantar_dual"))
                    generated_hint = int(dual_diag.get("valid_combinations", len(items)))
                else:
                    base_trace["dual_plantar_failure"] = dual_diag
            if not raw_items and getattr(policy, "seat_aware_lower", False):
                prior_lower_hits = _lower_collisions(body, prior[-1], asset)
                seat_outside = bool(prior[2] and not (-0.0001 <= float(prior[1]) <= 0.005))
                planted_outside = any(
                    intent_states[i] == "PLANTED" and not (
                        PLANT_LOW_M - 1e-6 <= float(gaps[i]) <= PLANT_HIGH_M + 1e-6)
                    for i in range(2))
                if seat_outside or planted_outside or bool(prior_lower_hits):
                    seat_diag = {}
                    seat_items = _seat_aware_dual(
                        body, decoder, geometry, pose, trans, prior, asset, lift, planted,
                        known, confident, intent_states, policy,
                        diagnostics_out=seat_diag, max_candidates=max_candidates)
                    if seat_items:
                        seat_mode = ("seat_aware_recovery"
                                     if getattr(policy, "seat_recovery_mode", False)
                                     else "seat_aware_small")
                        for q, t, details in seat_items:
                            raw_items.append((q, t, dict(details), seat_mode))
                        generated_hint = max(
                            int(generated_hint or 0),
                            int(seat_diag.get("valid_combinations", len(seat_items))))
                    else:
                        base_trace["seat_aware_failure"] = seat_diag
            if not raw_items:
                small = _small(body, decoder, geometry, pose, trans, prior, asset, lift, confident,
                               edge_active=True)
                if small is not None:
                    raw_items.append((small[0], small[1], dict(small[2]), "small_plantar"))
    if not raw_items:
        if large_trigger:
            base_trace["reject_reason"] = "no bounded root + leg candidate passed floor, seat and lower CAD"
        return [], base_trace
    candidates = []
    for index, (q, t, details, mode_name) in enumerate(raw_items):
        assert torch.equal(q[LOCKED], pose[LOCKED])
        assert torch.equal(t[[0, 2]], trans[[0, 2]])
        after_measure = _measure(body, q, t, geometry, asset)
        trace = dict(base_trace)
        trace.update(mode=mode_name, after=_summary(after_measure), **details)
        trace["plantar_after"] = _plantar_report(after_measure[0], lift, planted, known, intent_details)
        selected_ids = details.get("selected_candidate_ids")
        if selected_ids is None and isinstance(details.get("plantar_secondary"), dict):
            selected_ids = details["plantar_secondary"].get("selected_candidate_ids")
        if selected_ids:
            sig = "|".join(f"{side}:{selected_ids[side]}" for side in sorted(selected_ids))
        else:
            sig = f"r{float(details.get('root_z_delta_mm', 0.0)):.3f}"
        candidate_id = f"{mode_name}:{index}:{sig}"
        trace["lower_candidate_id"] = candidate_id
        trace["lower_candidate_index"] = index
        trace["lower_candidate_stable_lower"] = bool(getattr(policy, "stable_lower", False))
        trace["lower_candidates_generated"] = max(int(generated_hint or 0), len(raw_items))
        candidates.append({"pose": q, "translation": t, "trace": trace,
                           "candidate_id": candidate_id, "mode": mode_name})
    return candidates[:max_candidates], base_trace


def refine_lower_candidates(model, result, asset, evidence, *, allow_large=True, policy=None,
                            max_candidates=None):
    policy = resolve_policy(policy)
    if max_candidates is None:
        max_candidates = int(getattr(policy, "lower_beam_width", 1) or 1)
    max_candidates = max(1, int(max_candidates))
    return _refine_lower_beam_impl(model, result, asset, evidence, allow_large=allow_large,
                                   policy=policy, max_candidates=max_candidates)


@torch.inference_mode()
def refine_lower(model, result, asset, evidence, *, allow_large=True, policy=None):
    """Return a refined 55-joint pose, native translation, and CAD diagnostics."""
    policy = resolve_policy(policy)
    pose, trans = result["pose"], result["translation"]
    if not bool(torch.isfinite(pose).all()) or not bool(torch.isfinite(trans).all()):
        raise ValueError("Refine lower received nonfinite pose or translation")
    if (getattr(policy, "stable_lower", False) or getattr(policy, "joint_lower_search", False)
            or getattr(policy, "seat_aware_lower", False)):
        candidates, fallback = _refine_lower_beam_impl(
            model, result, asset, evidence, allow_large=allow_large, policy=policy,
            max_candidates=int(getattr(policy, "lower_beam_width", 1) or 1)
            if getattr(policy, "joint_lower_search", False) else 1)
        if not candidates:
            return pose, trans, fallback
        chosen = candidates[0]
        return chosen["pose"], chosen["translation"], chosen["trace"]
    body = model.body
    geometry = model.regress.backbone.regions
    decoder = model.regress.backbone.decoder
    measured_since = perf_counter()
    prior = _measure(body,pose,trans,geometry,asset,vertices=result.get("vertices"))
    timings = {"initial_measurement_ms": (perf_counter() - measured_since) * 1000.}
    gaps = prior[0].amin(dim=1)
    diag = result.get("trace",{}).get("diagnostic",{})
    probs = diag.get("plantar", {}).get("planted_probability")
    probabilities = None if probs is None else probs[0]
    components = _intent_components(gaps, evidence, asset, probabilities)
    lift, confident, enough, vis_heights = (components["lift"], components["confident_ground"],
                                            components["enough"], components["relative"])
    intent_details = _classify_intent(components, gaps)
    intent_states = [row["state"] for row in intent_details]
    planted = torch.tensor([state == "PLANTED" for state in intent_states], dtype=torch.bool, device=pose.device)
    known = components["enough"] | components["prob_ground"] | lift
    seat_correction = diag.get("seat_feedback",{}).get("root_delta_m")
    saturated = seat_correction is not None and float(seat_correction[0]) >= 0.0099
    seat_penetrated = prior[2] and float(prior[1]) < -0.0001
    bilateral_float = bool((gaps > FLOATING_M).all() & ~lift.any())
    seat_or_float = bool(seat_penetrated and saturated or bilateral_float)
    large_trigger = allow_large and prior[2] and seat_or_float and bool(enough.all())
    trace = dict(mode="unchanged", before=_summary(prior), after=_summary(prior),
        protecting_lift=lift.tolist(), confident_ground=confident.tolist(),
        visual_station_min_gap_mm=(vis_heights * 1000).tolist(), seat_feedback_saturated=saturated,
        timing=timings,
        large_trigger=large_trigger, large_reason=dict(saturated_seat=bool(seat_penetrated and saturated),
            bilateral_float_no_lift=bilateral_float),
        solver_policy=policy.to_dict(), foot_intent=intent_details,
        plantar_before=_plantar_report(prior[0], lift, planted, known, intent_details),
        plantar_after=_plantar_report(prior[0], lift, planted, known, intent_details))
    candidate = _large(model,decoder,geometry,pose,trans,prior,asset,lift,diag,ROOT_LIMIT_M,
                       timings=timings, policy=policy) if large_trigger else None
    mode = "seated_root_and_legs"
    if candidate is None and not large_trigger:
        compound_ms = {}
        candidate = _compound(model,decoder,geometry,pose,trans,prior,asset,lift,compound_ms, policy=policy)
        if compound_ms:
            timings["compound"] = compound_ms
        mode = "small_seat_plantar"
    if candidate is None:
        if policy.dual_plantar:
            dual_diag = {}
            candidate = _small_dual(body, decoder, geometry, pose, trans, prior, asset, lift, planted,
                                    known, confident, intent_states, policy, edge_active=True,
                                    diagnostics_out=dual_diag, max_root_shift_m=0.002)
            mode = "small_plantar_dual"
            if candidate is None:
                trace["dual_plantar_failure"] = dual_diag
                candidate = _small(body,decoder,geometry,pose,trans,prior,asset,lift,confident,edge_active=True)
                mode = "small_plantar"
        else:
            candidate = _small(body,decoder,geometry,pose,trans,prior,asset,lift,confident,edge_active=True)
            mode = "small_plantar"
    if candidate is None:
        if large_trigger:
            trace["reject_reason"] = "no bounded root + leg candidate passed floor, seat and lower CAD"
        return pose, trans, trace
    q, t, details = candidate
    assert torch.equal(q[LOCKED],pose[LOCKED])
    assert torch.equal(t[[0,2]],trans[[0,2]])
    after_measure = _measure(body,q,t,geometry,asset)
    trace.update(mode=mode, after=_summary(after_measure), **details)
    trace["plantar_after"] = _plantar_report(after_measure[0], lift, planted, known, intent_details)
    return q, t, trace


@torch.inference_mode()
def recheck_lower(model, pose, translation, asset, evidence, lower_trace, *, max_root_mm=1.,
                  policy=None):
    """Check the final skinned floor and seat after upper pose-blend changes."""
    policy = resolve_policy(policy)
    geometry = model.regress.backbone.regions
    decoder = model.regress.backbone.decoder
    body = model.body
    prior = _measure(body,pose,translation,geometry,asset)
    lift = torch.as_tensor(lower_trace.get("protecting_lift",[False,False]), device=pose.device)
    confident = torch.as_tensor(lower_trace.get("confident_ground",[False,False]), device=pose.device)
    intents = lower_trace.get("foot_intent")
    if intents is None:
        intent_states = ["LIFTED" if bool(lift[i]) else ("PLANTED" if bool(confident[i]) else "UNCERTAIN")
                         for i in range(2)]
    else:
        intent_states = [row.get("state", "UNCERTAIN") for row in intents]
    planted = torch.tensor([state == "PLANTED" for state in intent_states], dtype=torch.bool, device=pose.device)
    known = torch.ones(2, dtype=torch.bool, device=pose.device)
    if policy.dual_plantar:
        candidate = _small_dual(body, decoder, geometry, pose, translation, prior, asset, lift, planted,
                                known, confident, intent_states, policy, edge_active=False,
                                strict_window=False)
        if candidate is None:
            candidate = _small(body,decoder,geometry,pose,translation,prior,asset,lift,confident,edge_active=False)
    else:
        candidate = _small(body,decoder,geometry,pose,translation,prior,asset,lift,confident,edge_active=False)
    if candidate is None and lower_trace.get("mode") == "seated_root_and_legs" and prior[2]:
        collisions = _lower_collisions(body,prior[-1],asset)
        unacceptable = float(prior[1]) < -0.0001 or bool(collisions) or prior[3] < -0.0001
        if unacceptable and max_root_mm > 0:
            # Last pass uses the just-solved physical station centres, never the
            # original floating station heights. Root X/Y stay frozen.
            diag = {"target": {"stations": prior[4].reshape(1,4,3)}}
            candidate = _large(model,decoder,geometry,pose,translation,prior,asset,lift,diag,
                               min(1.,max_root_mm) * 0.001, preserve_ankle_frame=True, policy=policy)
    if candidate is None:
        return pose, translation, dict(mode="unchanged",before=_summary(prior),after=_summary(prior))
    q,t,details = candidate
    assert torch.equal(q[LOCKED],pose[LOCKED]) and torch.equal(t[[0,2]],translation[[0,2]])
    return q, t, dict(mode="lower_final_recheck", before=_summary(prior),
                      after=_summary(_measure(body,q,t,geometry,asset)),**details)
