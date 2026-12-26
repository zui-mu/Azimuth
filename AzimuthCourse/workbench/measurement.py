"""Read-only flexion measurements on the selected furniture-frame body (metres)."""
import math

import numpy as np

from azimuth.general.g1 import JOINT_IDS, POINT_NAMES
from .data import digest, read


CHAINS = {
    'left_knee': (1, 4, 7), 'right_knee': (2, 5, 8),
    'left_elbow': (16, 18, 20), 'right_elbow': (17, 19, 21),
}
PARTS = dict(hip='髋', knee='膝', ankle='踝', shoulder='肩', elbow='肘', wrist='腕')
SOURCES = {'T4': 'corrected_triangulation', 'C2': 'reliability',
           'C3': 'calibrated', 'C4': 'calibrated'}
LOW = .16  # Same threshold as the observation layer.


def checked_final(out, run, choice):
    """Validate the selected stage AND both exported geometries before presentation."""
    stage = run.get('selected_stage')
    folder = out / 'final'
    checks = read(folder / 'checks.json')
    branch = 'raw' if stage == 'T4' else 'cp2'
    if (run.get('status') != 'COMPLETE' or stage not in SOURCES
            or not run.get('selection_policy') or run['selection_policy'] != choice.get('actual_policy')
            or stage != choice.get('selected_stage') or stage != checks.get('selected_stage')
            or any(b != branch for b in (run.get('branch'), choice.get('selected_branch'), checks.get('branch')))
            or choice.get('decision', {}).get('stage', stage) != stage):
        raise ValueError('最终人体与策略或选支记录不一致，已停止测量')
    pose_hash = digest(folder / 'pose.npz')
    if (any(doc.get('pose_sha256') != pose_hash for doc in (run, choice, checks))
            or digest(folder / 'mesh.npz') != choice.get('mesh_sha256')):
        raise ValueError('最终姿态或网格摘要不一致，已停止测量')
    with np.load(folder / 'pose.npz') as pose, np.load(folder / 'mesh.npz') as mesh:
        for key, size in [('joints', 55), ('vertices', 10475)]:
            pts = pose[key]
            if (pts.shape != (size, 3) or not np.isfinite(pts).all()
                    or not np.array_equal(pts, mesh[key])):
                raise ValueError('最终姿态和网格几何不一致或无效，无法计算')
        return pose['joints'], pose['vertices'], mesh['faces']


def selected_evidence(out, choice):
    """Cross-check selected evidence, never borrow missing data from a sibling."""
    folder = out / 'skeleton'
    selected = folder / 'selected.npz'
    source = folder / (SOURCES[choice['selected_stage']] + '.npz')
    if not selected.exists() or not source.exists():
        return None
    fields = ('joint_ids', 'joint_names', 'valid_3d', 'support_views', 'reliability_3d',
              'assignment', 'occluded', 'points_m')
    result = {}
    with np.load(selected) as saved, np.load(source) as branch:
        for key in fields:
            if key not in saved or key not in branch:
                continue
            a, b = saved[key], branch[key]
            if not np.array_equal(a, b, equal_nan=a.dtype.kind == 'f'):
                raise ValueError('观测与实际采用分支不一致，已停止测量')
            result[key] = a
    return result


def flexion(points):
    """Return degrees and sampled points of the *same* unsigned 3D angle."""
    unavailable = dict(degrees=None, arc=[])
    try:
        p = np.asarray(points, dtype=np.float64)
    except (ValueError, TypeError):
        return unavailable
    if p.shape != (3, 3) or not np.isfinite(p).all():
        return unavailable
    u, v = np.diff(p, axis=0)
    lu, lv = np.linalg.norm([u, v], axis=1)
    if min(lu, lv) <= 1e-8 or not np.isfinite([lu, lv]).all():
        return unavailable
    u, v = u / lu, v / lv
    normal = np.cross(u, v)
    sine = np.linalg.norm(normal)
    theta = math.atan2(sine, u @ v)
    if sine < 1e-12:
        # At 180° no unique bending plane exists. Use a stable perpendicular.
        normal = np.cross(u, np.eye(3)[np.argmin(abs(u))])
    tangent = np.cross(normal / np.linalg.norm(normal), u)
    t = np.linspace(0., theta, 49)[:, None]
    arc = p[1] + .33 * min(lu, lv) * (np.cos(t) * u + np.sin(t) * tangent)
    return dict(degrees=math.degrees(theta), arc=arc.tolist())


def columns(obs):
    """Map SMPL-X ID to Body12 column. Never index Body12 by a model joint ID."""
    if obs is None:
        return {}
    ids, names = obs.get('joint_ids'), obs.get('joint_names')
    if ids is None or names is None:
        return {}
    if (ids.shape != (12,) or names.shape != (12,) or ids.dtype.kind not in 'iu'
            or dict(zip(ids, names)) != dict(zip(JOINT_IDS, POINT_NAMES))):
        raise ValueError('观测关节名称与编号不匹配，已停止测量')
    return {int(j): i for i, j in enumerate(ids)}


def _point(joint, obs, index):
    slot = JOINT_IDS.index(joint)
    side, part = POINT_NAMES[slot].split('_')
    row = dict(name=('左' if side == 'left' else '右') + PARTS[part],
               views=None, low=None, valid=None, remapped=None, occluded=None, conflict=False)
    if joint not in index:
        return row
    i = index[joint]
    valid, support = obs.get('valid_3d'), obs.get('support_views')
    rel, assignment, occ = obs.get('reliability_3d'), obs.get('assignment'), obs.get('occluded')
    if valid is not None and valid.shape == (12,) and valid.dtype.kind == 'b':
        row['valid'] = bool(valid[i])
    if support is not None and support.shape == (12, 3) and support.dtype.kind == 'b':
        row['views'] = int(support[i].sum())
        if occ is not None and occ.shape == (12, 3):
            row['occluded'] = int(np.count_nonzero(support[i] & occ[i]))
    if rel is not None and rel.shape == (12,) and np.isfinite(rel[i]) and row['valid']:
        row['low'] = bool(rel[i] < LOW)
    if assignment is not None and assignment.shape == (3, 12) and assignment.dtype.kind in 'iu':
        # Values refer to original detector slots, even when the selected columns move.
        src = assignment[:, i]
        row['remapped'] = bool(np.any(src != slot))
        row['conflict'] = bool(np.any((src != slot) & (src != (slot ^ 1))) or
                               np.any((assignment == src[:, None]).sum(1) != 1))
    return row


def measurements(joints, obs, choice):
    index = columns(obs)
    stage = choice['selected_stage']
    delta = choice.get('decision', {}).get('deltas', {}).get(stage, {})
    result = {}
    for key, ids in CHAINS.items():
        chain = '1' if 'knee' in key else '0'
        ident = delta.get('identity', {}).get(chain)
        points = [_point(j, obs, index) for j in ids]
        missing = [p['name'] for p in points if p['valid'] is False]
        unknown = any(p['valid'] is None or p['views'] is None or p['remapped'] is None or
                      (p['valid'] and p['low'] is None) for p in points)
        low = [p['name'] for p in points if p['valid'] and
               (p['low'] or (p['views'] is not None and p['views'] < 2))]
        conflict = any(p['conflict'] for p in points) or 'identity_loss:' + chain in delta.get('alerts', [])
        caution = ident == 'uncertain' or any(p['remapped'] for p in points)
        status = ('missing' if missing else 'conflict' if conflict else 'unknown' if unknown else
                  'low' if low else 'review' if caution else 'supported')
        geo = flexion(joints[list(ids)])
        result[key] = dict(ids=ids, points=points, status=status, missing=missing, low=low,
                           identity=ident, conflict=conflict, unknown=unknown,
                           display=status in ('supported', 'low', 'review') and geo['degrees'] is not None,
                           **geo)
    return result
