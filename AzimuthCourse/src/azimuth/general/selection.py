"""Course-15A. Pure decision on runtime evidence, independent of case names."""
import numpy as np
from . import environment
from .g1 import JOINT_IDS, MIN_PARALLAX_DEG

GUARDED = 'cp2_guarded_v1'
GROUND_MM = .0001

# Standalone runtime subset of placement-skin/1. Retain full triangle counts
# separately: a strict crossing inside an eye is not a limb through the torso.
REGIONS = (
    [0, 3, 6, 9, 12, 13, 14], [16], [18], [20, *range(25, 40)],
    [17], [19], [21, *range(40, 55)], [1], [4], [7, 10],
    [2], [5], [8, 11], [15, 22, 23, 24],
)


def region_hits(body, pairs):
    w = body.weights.numpy()
    mass = np.stack([w[:, ids].sum(1) for ids in REGIONS], axis=1)
    owner = np.where(mass.max(1) >= .5, mass.argmax(1), -1)
    tri = owner[body.faces]
    label = np.where((tri == tri[:, :1]).all(1), tri[:, 0], -1)
    # Conservative runtime veto also covers palm-thigh interfaces.
    result = {}
    for i, j in pairs:
        a, b = sorted((label[i], label[j]))
        if a >= 0 and a != b:
            key = f'{a}/{b}'
            result[key] = result.get(key, 0) + 1
    return result


def evidence(body, mesh, floor, fit, review, *, checked=None):
    contract, _, d, _ = review
    ok = d['valid_3d']
    used = d['support_views']
    if not ok.any() or np.any(used.sum(1)[ok] < 2) or used[~ok].any():
        raise ValueError('missing_stereo')
    if (used & ~contract.effective_valid().T).any() or not np.all(
            d['parallax_deg'][ok] >= MIN_PARALLAX_DEG):
        raise ValueError('invalid_support')
    ix = d['assignment']
    expected = np.arange(12)
    if not (np.sort(ix, axis=1) == expected).all() or (ix // 2 != expected // 2).any():
        raise ValueError('invalid_identity')
    for j, v in zip(*np.where(used)):
        cam = contract.cameras[v]
        for point in (d['points_m'][j], fit['joints'][JOINT_IDS[j]]):
            if not np.isfinite(point).all() or not cam.project(point)[1] > 0:
                raise ValueError('invalid_depth')
    checks = checked if checked is not None else environment.checks(body, mesh, floor, fit)
    problems = []
    if checks['ground_mm'] > GROUND_MM:
        problems.append('ground')
    for key in ('pairs', 'inside', 'wrapped'):
        if checks[key]:
            problems.append(key)
    residual = abs(d['bone_residual'][:8])
    joints = fit['joints']
    axis = joints[[16, 17]].mean(0) - joints[[1, 2]].mean(0)
    if np.linalg.norm(axis) < 1e-6:
        raise ValueError('degenerate_torso')
    return dict(valid=True, joints=np.flatnonzero(ok).tolist(),
                support=int(used.sum()), swaps=int((ix != expected).sum() // 2),
                long_bone_outliers=int((residual > .2).sum()),
                torso=(axis / np.linalg.norm(axis)).tolist(),
                region_hits=region_hits(body, checks['strict_self']),
                strict_count=len(checks['strict_self']),
                violations=checks['limits']['violations'], problems=problems,
                environment_ok=not problems and checks['cad'] == 'pass',
                **{k: checks[k] for k in ('ground_mm', 'cad', 'depth_mm', 'pairs', 'inside', 'wrapped')})


def choose(raw, cp):
    """Return the selected stage and ordered veto evidence. No fitting or labels."""
    if not raw['valid'] and not cp['valid']:
        raise ValueError('No usable T4 or C3 candidate')
    if not cp['valid']:
        return 'T4', ['invalid_cp2']
    if not raw['valid']:
        return 'C3', ['invalid_raw']
    veto = []
    if set(raw['joints']) - set(cp['joints']) or raw['support'] - cp['support'] >= 3:
        veto.append('lost_support')
    if cp['long_bone_outliers'] > raw['long_bone_outliers']:
        veto.append('bone_outliers')
    if np.dot(cp['torso'], raw['torso']) < np.cos(np.deg2rad(35)):
        veto.append('torso_drift')
    if set(cp['violations']) - set(raw['violations']):
        veto.append('new_limit')
    if any(n > raw['region_hits'].get(pair, 0) for pair, n in cp['region_hits'].items()):
        veto.append('new_crossing')
    if raw['environment_ok'] and not cp['environment_ok']:
        veto.append('lost_environment')
    if cp['cad'] not in ('pass', 'fail'):
        veto.append('unknown_cad')
    if set(cp['problems']) - set(raw['problems']):
        veto.append('new_penetration')
    if any(cp[k] > raw[k] + GROUND_MM for k in ('ground_mm', 'depth_mm')):
        veto.append('deeper')
    if (cp['ground_mm'] + cp['depth_mm'] >= raw['ground_mm'] + raw['depth_mm']
            and any(cp[k] > raw[k] for k in ('pairs', 'inside', 'wrapped'))):
        veto.append('more_intersections')
    return ('T4' if veto else 'C3'), veto
