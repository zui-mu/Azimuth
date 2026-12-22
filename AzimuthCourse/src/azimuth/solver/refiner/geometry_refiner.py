"""An optional, bounded CAD step after a frozen Unified v1 prediction."""

from dataclasses import dataclass
from time import perf_counter

import torch

from azimuth.core.collision import TRIANGLE_TOLERANCE_M, assess_mesh
from azimuth.prediction.unified import axis_angle_to_matrix, contact_geometry_inputs, pack_pose, validate_cad


LOWER_JOINTS = {1, 2, 4, 5, 7, 8, 10, 11}
ARMS = ((16, 18, 20), (17, 19, 21))
TOL_MM = 1000. * TRIANGLE_TOLERANCE_M
SEAT_CAP_MM = 5.


@dataclass(frozen=True)
class Limits:
    degrees: float
    wrist_mm: float
    root_mm: float


SMALL = Limits(15., 15., 2.)
LARGE = Limits(55., 125., 100.)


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


def guard_arms(previous, candidate):
    if not previous or not candidate:
        return None
    for side, old in previous['hands'].items():
        new = candidate['hands'][side]
        if old['state'] == 'free':
            if old['contact'] and not new['contact']:
                return 'created_free_hand_contact'
        elif old['contact_legacy'] and not new['contact_legacy']:
            return 'lost_observed_hand_contact'
        if any(count > old['self_triangle_pairs'].get(name, 0)
               for name, count in new['self_triangle_pairs'].items()):
            return 'worsened_body_self_intersection'
    return None


def candidate_rank(geometry, upper, motion, *, visual_wrist_mm=0.):
    triangles = sum(geometry['intersecting_triangles_by_component'].values())
    containment = sum(depth > TOL_MM for depth in geometry['sampled_penetration_mm_by_component'].values())
    ground = geometry['ground_penetration_mm'] > TOL_MM
    seat = seat_fails(geometry)
    free_conflicts = sum(hand['state'] == 'free' and not hand['contact']
                         for hand in upper['hands'].values()) if upper else 0
    # Large contact moves also use the frozen three-view wrist observation.
    # Reference landmarks and reference geometry are never part of this rank.
    contacts = (free_conflicts, *upper['deficit'][:3]) if upper else (0,)
    contact_slack = upper['deficit'][-1] if upper else 0.
    return (int(ground) + int(triangles > 0 or containment > 0) + int(seat > 0),
            contacts, triangles, geometry['ground_penetration_mm'] if ground else 0.,
            visual_wrist_mm, contact_slack, motion['joint_max_deg'], sum(motion['wrist_mm']))


def wrist_cue_error_mm(joints, evidence, route):
    weights = evidence['hand_confidence'][:, 0] * evidence['hand_valid'][:, 0]
    weights = weights * weights.new_tensor([state in (0, 1) for state in route])
    observed = evidence['hand_xyz_m'][:, 0]
    weights = weights.masked_fill(~torch.isfinite(observed).all(-1), 0.)
    error = (joints[[20, 21]] - torch.nan_to_num(observed, posinf=0., neginf=0.)).norm(dim=1)
    return float(1000. * torch.dot(error, weights) / weights.sum().clamp_min(1.e-8))


def already_supported(quality, large):
    """Extra palm targets apply to failed contacts, not a sound accepted pose."""
    if quality is None:
        return False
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
    """Explicit second-stage experiment. Imported components operate on fixed weights."""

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

    @torch.inference_mode()
    def refine(self, result, asset, evidence):
        from .lower_refiner import refine_lower, recheck_lower
        from .upper_refiner import refine_upper, upper_quality

        validate_cad(asset)
        start = perf_counter()
        stage_ms = {'lower_search': 0., 'upper_search': 0., 'exact_review': 0.,
                    'seed_preparation': 0.}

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
        pose, translation, lower_trace = measured('lower_search', refine_lower, model, result, asset, evidence)
        _, root_step = rigid_step_error(translation - baseline['translation'], model.body.model_to_chair)
        large = lower_trace.get('mode') == 'seated_root_and_legs'
        limits = LARGE if large else SMALL
        if (not use_upper or frozen_route == [2, 2]) and torch.equal(pose, baseline['pose']) \
                and torch.equal(translation, baseline['translation']):
            elapsed = (perf_counter()-start)*1000.
            trace = {'mode': 'small', 'chosen': 'v1', 'frozen_hand_route': frozen_route,
                     'applied_route': frozen_route, 'rail_abstentions_considered': [], 'lower': lower_trace,
                     'proposals': [], 'motion': trace_motion(baseline,baseline,model.body),
                     'upper_seed': None, 'stage_times_ms': {**stage_ms,'total':elapsed},
                     'elapsed_ms': elapsed,'limits':limits.__dict__.copy(),
                     'root_candidate_z_mm': root_step,'final_sole_recheck':None}
            return _copy_prediction({**result, 'refiner_trace': trace})
        abstentions = []
        if use_upper and not large and 0 in route:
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
                                  vertices=bundle['vertices']) if use_upper else None
            physics = upper['physics'] if upper else physical_metrics(bundle['vertices'], model.body, asset)
            return physics, upper

        baseline_physics, baseline_upper = measured('exact_review', inspect, baseline)
        before_motion = trace_motion(baseline, baseline, model.body)
        initial_visual = wrist_cue_error_mm(baseline['joints'], evidence, route) if large else 0.
        best = (candidate_rank(baseline_physics, baseline_upper, before_motion, visual_wrist_mm=initial_visual),
                'v1', baseline, before_motion, baseline_upper)
        inspected = []
        audited = {'v1': best}

        def consider(label, q, t, *, arm_trace=None):
            nonlocal best
            row = {'stage': label}
            if arm_trace is not None:
                row['upper'] = arm_trace
            inspected.append(row)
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
            rejection = guard_arms(baseline_upper, upper)
            if rejection:
                row['rejected'] = rejection
                return
            visual_mm = wrist_cue_error_mm(candidate['joints'], evidence, route) if large else 0.
            rank = candidate_rank(geometry, upper, motion, visual_wrist_mm=visual_mm)
            row['rank'] = rank
            audited[label] = (rank, label, candidate, motion, upper)
            if rank < best[0]:
                best = audited[label]

        lower_label = 'lower+rail_abstention' if abstentions else 'lower'
        consider(lower_label, pose, translation)
        chosen_seed = None
        if use_upper and any(s in (0, 1) for s in route):
            if large:
                seed = measured('seed_preparation', self._large_arm_seed,
                                result, pose, translation, asset, evidence, route)
                consider('lower+v1_arm_resolve', seed, translation)
            seeds = [audited[label] for label in (lower_label, 'lower+v1_arm_resolve') if label in audited]
            selected = min(seeds, key=lambda item: item[0]) if seeds else audited['v1']
            if not large and best[1] != 'v1':
                selected = best
            chosen_seed, selected_model, quality = selected[1], selected[2], selected[4]
            if not already_supported(quality, large):
                candidate, arm_trace = measured('upper_search', refine_upper, model,
                    selected_model['pose'], selected_model['translation'], asset, evidence, route, large=large,
                    anchor_pose=baseline['pose'],anchor_translation=baseline['translation'])
                finalists_ms = sum(side.get('exact_ms',0.) for side in arm_trace.get('moves', []))
                finalists_ms = min(finalists_ms, stage_ms['upper_search'])
                stage_ms['upper_search'] -= finalists_ms
                stage_ms['exact_review'] += finalists_ms
                consider(chosen_seed + '+upper', candidate, selected_model['translation'], arm_trace=arm_trace)

        tail = None
        if 'upper' in best[1] or 'v1_arm_resolve' in best[1]:
            label, chosen = best[1:3]
            final_q, final_t, tail = measured('lower_search', recheck_lower, model, chosen['pose'],
                                            chosen['translation'], asset, evidence, lower_trace, max_root_mm=1.)
            if not (torch.equal(final_q, chosen['pose']) and torch.equal(final_t, chosen['translation'])):
                _, extra_mm = rigid_step_error(final_t - chosen['translation'], model.body.model_to_chair)
                if abs(extra_mm) <= 1.0001:
                    consider(label + '+sole_recheck', final_q, final_t)
        _, label, chosen, motion, _ = best
        elapsed_ms = (perf_counter() - start) * 1000.
        trace = {'mode': 'large' if large else 'small', 'chosen': label, 'frozen_hand_route': frozen_route,
                 'applied_route': route if label != 'v1' else frozen_route,
                 'rail_abstentions_considered': abstentions, 'lower': lower_trace,
                 'proposals': inspected, 'motion': motion,
                 'upper_seed': chosen_seed, 'stage_times_ms': {**stage_ms, 'total': elapsed_ms},
                 'root_candidate_z_mm': root_step, 'final_sole_recheck': tail,
                 'elapsed_ms': elapsed_ms, 'limits': limits.__dict__.copy()}
        return _copy_prediction({**result, **chosen, 'packed': pack_pose(chosen['pose'], chosen['translation']),
                                 'refiner_trace': trace})
