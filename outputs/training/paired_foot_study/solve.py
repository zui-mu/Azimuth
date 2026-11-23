"""Try both plausible foot states while requiring contact, geometry, and reprojection checks."""
import math
from typing import NamedTuple

import torch

from data import feet
import guarded
from stable_fit import STARTS, canonical, previous_targets
from support_solver import fit_support

previous = feet.previous
MARGINS = (0., .12, .25)
HEIGHT_WEIGHTS = (.10, .30)
PROBABILITY_WEIGHTS = (.5, 2.)
STATE_NAMES = ('ground', 'left', 'right')


class Proposal(NamedTuple):
    pose: torch.Tensor
    translation: torch.Tensor
    checks: dict


def physics(measurement):
    gap = previous.seat_gap(measurement)
    return (previous.clear(measurement), gap is not None and -.1 <= gap <= 5.)


def state_target(raw, state):
    label = torch.arange(3, device=raw.device).eq(state).float()
    return feet.planted_heights(label[None], raw[None])[0]


def fit_state(runtime, q, t, sample, start_measurement, start_joints, obs, baseline_px, support, target):
    mesh = runtime.constraints(sample['asset'])
    target = (target * 5.).round() / 5.
    attempts = []
    accepted = []
    for start_id, offset in enumerate(((0., 0., 0.), *STARTS), start=-1):
        if start_id < 0:
            pose, translation, measured, joints = q, t, start_measurement, start_joints
        else:
            pose, translation = fit_support(mesh, q, t + t.new_tensor(offset), (target / 1000.).tolist(),
                                            seated_sides=support, image_loss=lambda j: previous.image_scores(obs, j)[0],
                                            max_updates=52)
            measured, joints = runtime.measurement(pose, translation, sample['asset'])
        heights = previous.foot_heights(measured)
        drift = (joints[:22] - start_joints[:22]).norm(dim=-1).mean().item() * 1000.
        px = float(previous.image_scores(obs, joints)[1])
        collision_free, seated = physics(measured)
        matches = torch.equal(heights > 8., target > 8.)
        error = (heights - target).abs()
        flags = dict(collision=collision_free, seat=seated, state=matches, height=float(error.max()) <= 6.,
                     drift=drift <= 35., projection=px <= baseline_px + 4.)
        method = 'unchanged' if start_id < 0 else f'start_{start_id + 1}'
        attempt = dict(method=method, feet=heights.tolist(), px=px, drift=drift,
                       seat_gap_mm=previous.seat_gap(measured),
                       ground_penetration_mm=measured['ground_penetration_mm'],
                       failed=[flag for flag, passed in flags.items() if not passed])
        attempts.append(attempt)
        if all(flags.values()):
            checks = dict(initial=start_measurement, final=measured, method=method,
                          collision_free=True, seat_supported=True, target_contact_reached=True,
                          target_height_mm=target.tolist(), joint_drift_mm=drift, image_px=px,
                          image_change_px=px - baseline_px, used='ambiguous_foot')
            accepted.append(Proposal(pose, translation, checks))
            if start_id < 0 or (float(error.mean()) <= 2. and float(error.max()) <= 3.5):
                break
    return accepted, attempts


def hypotheses(runtime, sample, logits, raw, max_margin):
    probability = logits.softmax(-1)
    top = torch.argsort(probability, descending=True, stable=True)[:2].tolist()
    margin = float(probability[top[0]] - probability[top[1]])
    if margin > max_margin:
        return margin, [], {}
    q, t = canonical(sample['q'], sample['t'])
    before, joints = runtime.measurement(q, t, sample['asset'])
    _, support = previous_targets(before, sample['contact'])
    obs = previous.image_evidence(sample['tokens'][:, :previous.RGB_DIM], joints)
    baseline_px = float(previous.image_scores(obs, joints)[1])
    choices, traces = [], {}
    for state in top:
        candidates, attempts = fit_state(runtime, q, t, sample, before, joints, obs, baseline_px, support,
                                         state_target(raw, state))
        traces[STATE_NAMES[state]] = attempts
        for proposal in candidates:
            current = previous.foot_heights(proposal.checks['final'])
            choices.append((state, proposal, float((current - raw).abs().mean()), float(probability[state])))
    return margin, choices, traces


def select(baseline, margin, candidates, traces, policy):
    if policy['margin'] <= 0. or margin > policy['margin']:
        return baseline
    if not candidates:
        return Proposal(baseline.pose, baseline.translation, dict(baseline.checks, hypotheses=traces))
    scored = []
    for state, proposal, deviation, probability in candidates:
        score = (proposal.checks['image_px'] + policy['height_weight'] * deviation
                 - policy['probability_weight'] * math.log(max(probability, 1e-6))
                 + .025 * proposal.checks['joint_drift_mm'])
        scored.append((score, state, proposal))
    score, state, selection = min(scored, key=lambda x: (x[0], x[1]))
    return Proposal(selection.pose, selection.translation, dict(selection.checks,
                    hypotheses=traces, chosen_state=STATE_NAMES[state], state_score=score))


def baseline_fit(runtime, sample, logits, raw):
    target = feet.planted_heights(logits[None], raw[None])[0]
    return Proposal(*guarded.refine(runtime, sample['q'], sample['t'], sample['tokens'],
                                    sample['asset'], sample['contact'], target))


def refine(runtime, sample, logits, raw, policy):
    baseline = baseline_fit(runtime, sample, logits, raw)
    return select(baseline, *hypotheses(runtime, sample, logits, raw, policy['margin']), policy)
