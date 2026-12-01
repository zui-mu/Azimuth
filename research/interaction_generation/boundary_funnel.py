"""Explicit P5 preflight for one target body and original CAD, in metres."""

from dataclasses import dataclass
from itertools import product

import igl
import numpy as np
from scipy.spatial.transform import Rotation
import torch

from .solver_core import sample_atlas


TORSO_CAP_DEG = 30.
KNEE_CAP_DEG = 40.
SEATED_THIGH_DESCENT_DEG = 25.
UNDER_FRACTION = .70
REACH_SLACK_M = .02
TIERS = {'mandatory_core', 'conditional_secondary', 'soft_pose_prior'}
LEG_JOINTS = ((1, 4, 7), (2, 5, 8))
ARM_JOINTS = ((16, 18, 20), (17, 19, 21))


@dataclass(frozen=True)
class BoundarySpec:
    kind: str
    under_surface: str | None = None
    # Optional certified finite vertical faces bounding the seated hip channel.
    hip_walls: tuple[str, str] | None = None


@dataclass(frozen=True)
class BoundaryDecision:
    accepted: bool
    reasons: tuple[str, ...]
    contacts: tuple[dict, ...]
    exempted: tuple[dict, ...]
    soft_priors: tuple[dict, ...]
    unlocked_joints: tuple[int, ...]
    posture_weight: float
    metrics: dict


def classify(contacts, kind):
    result = []
    for edge in contacts:
        part, surface = edge['body_part'], edge['surface']
        accessory = kind == 'seated' and (part in {'back', 'upper_torso'} or
                    (part.endswith('_sole') and surface == 'ground'))
        tier = edge.get('tier', 'conditional_secondary' if accessory else 'mandatory_core')
        if tier not in TIERS:
            raise ValueError(f'Unknown P5 contact tier {tier!r}')
        result.append(dict(edge, tier=tier))
    return result


def unreachable_ground(seat_z, hip_above_seat, hip_to_sole):
    return bool(seat_z + hip_above_seat > hip_to_sole + REACH_SLACK_M)


def seated_vertical_reach(leg):
    thigh, shin, ankle_to_skin = leg
    return thigh*np.sin(np.deg2rad(SEATED_THIGH_DESCENT_DEG)) + shin + ankle_to_skin


def decode(body, q, t):
    with torch.inference_mode():
        v, j = body(torch.as_tensor(q, dtype=torch.float32), torch.as_tensor(t, dtype=torch.float32))
    return v.numpy(), j.numpy()


def _anatomy(body, sites):
    rest = body.rest_joints.numpy().astype(float)
    skin = body.template.numpy().astype(float)
    weights = body.weights.numpy()
    labels = weights.argmax(axis=1)
    pelvis = np.isin(labels, (0, 1, 2)) & (np.abs(skin[:, 1]-rest[0, 1]) <= .09)
    shoulder = (weights[:, [9, 12, 13, 14, 16, 17]].sum(axis=1) > .5) & (
        np.abs(skin[:, 1]-rest[16:18, 1].mean()) <= .055)

    def lengths(chain, part):
        points = rest[list(chain)]
        return tuple(np.linalg.norm(np.diff(points, axis=0), axis=1)) + (
            float(np.linalg.norm(skin[sites[part]]-points[-1], axis=1).max()),)

    return dict(leg=[lengths(c, f'{s}_sole') for c, s in zip(LEG_JOINTS, ('left', 'right'))],
                arm=[lengths(c, f'{s}_palm') for c, s in zip(ARM_JOINTS, ('left', 'right'))],
                torso=float(np.linalg.norm(np.diff(rest[[0, 3, 6, 9, 12]], axis=0), axis=1).sum()),
                hip_width=float(np.ptp(skin[pelvis, 0])), shoulder_width=float(np.ptp(skin[shoulder, 0])))


def _wall_channel(cad, walls):
    a, b = (np.asarray(cad.regions[key]) for key in walls)
    va, vb = cad.triangles[a].reshape(-1, 3), cad.triangles[b].reshape(-1, 3)
    na, nb = cad.normals[a].mean(axis=0), cad.normals[b].mean(axis=0)
    axis = int(np.argmax(np.abs(na[:2])))
    across = [i for i in range(3) if i != axis]
    overlap = np.minimum(va.max(axis=0), vb.max(axis=0))-np.maximum(va.min(axis=0), vb.min(axis=0))
    toward = vb.mean(axis=0)[axis]-va.mean(axis=0)[axis]
    if (np.any(overlap[across] <= 0) or abs(na[axis]) < .98 or abs(nb[axis]) < .98 or
            toward*na[axis] <= 0 or toward*nb[axis] >= 0):
        return None
    return abs(toward), axis, np.maximum(va.min(axis=0), vb.min(axis=0)), np.minimum(va.max(axis=0), vb.max(axis=0))


def _vertical_hits(triangles, xy):
    """Interpolate z on original faces with nonzero horizontal projection."""
    if not len(triangles):
        return np.empty((len(xy), 0))
    start = triangles[:, 0]
    u, v = np.moveaxis(triangles[:, 1:]-start[:, None], 1, 0)
    det = u[:, 0]*v[:, 1]-u[:, 1]*v[:, 0]
    dx, dy = (xy[:, None, :]-start[None, :, :2]).transpose(2, 0, 1)
    a = (dx*v[:, 1]-dy*v[:, 0])/det
    b = (dy*u[:, 0]-dx*u[:, 1])/det
    valid = (a >= -1.e-9) & (b >= -1.e-9) & (a+b <= 1.+1.e-9)
    return np.where(valid, start[:, 2]+a*u[:, 2]+b*v[:, 2], np.nan)


def under_space(cad, surface, low, high, girth):
    """Measure projected volume under the original top, then test straight swept envelopes."""
    low, high = np.asarray(low), np.asarray(high)
    ids = np.asarray(cad.regions[surface])
    top = cad.triangles[ids[cad.normals[ids, 2] > .5]]
    if not len(top) or not cad.closed:
        return dict(contained_fraction=0., open_sides=[], underside_clearance_mm=None)
    boundary = top.reshape(-1, 3)
    xy = np.array(list(product(*(np.linspace(a, b, 17) for a, b in zip(low[:2], high[:2])))))
    tops = np.fmax.reduce(_vertical_hits(top, xy), axis=1, initial=np.nan)
    underside = _vertical_hits(cad.triangles[cad.normals[:, 2] < -.5], xy)
    underside[underside >= tops[:, None]-1.e-6] = np.nan
    ceiling = np.fmax.reduce(underside, axis=1, initial=np.nan)
    height = max(float(high[2]-low[2]), 1.e-8)
    below = np.nan_to_num(np.clip((ceiling-low[2])/height, 0, 1))
    clearance = float(np.nanmin(ceiling)-high[2]) if np.isfinite(ceiling).any() else None
    sides = []
    for axis, sign in product(range(2), (-1, 1)):
        a, b = low.copy(), high.copy()
        across = 1-axis
        pad = max(0., (girth-(b[across]-a[across]))/2)
        a[across] -= pad
        b[across] += pad
        if sign < 0:
            a[axis] = min(a[axis], boundary[:, axis].min()-(high[axis]-low[axis]))
        else:
            b[axis] = max(b[axis], boundary[:, axis].max()+(high[axis]-low[axis]))
        # AABB rejection is conservative. With no overlapping triangle bounds and an
        # outside start, a swept box cannot cross any original CAD triangle.
        overlaps = list(cad.index.intersection(np.r_[a+1.e-7, b-1.e-7]))
        center = ((low+high)/2).reshape(1, 3)
        if not overlaps and abs(igl.winding_number(cad.vertices, cad.faces, center)[0]) < .5:
            sides.append(f'{"xy"[axis]}{"+" if sign > 0 else "-"}')
    return dict(contained_fraction=float(below.mean()), open_sides=sides,
                underside_clearance_mm=None if clearance is None else clearance*1000)


def _brace_compensation(cad, edges, joints, lengths, q, axes):
    relevant = [(edge, int(edge['body_part'].startswith('right'))) for edge in edges
                if edge['tier'] != 'soft_pose_prior' and edge['body_part'] in {'left_palm', 'right_palm'}
                and edge['surface'] in cad.regions and edge['role'] != 'clearance']
    if not relevant:
        return None
    pivot = joints[0].astype(float)
    lateral = joints[2].astype(float)-joints[1]
    lateral[2] = 0
    if np.linalg.norm(lateral) < 1.e-7:
        lateral = Rotation.from_rotvec(q[0].astype(float)).apply([-1., 0, 0]) @ axes.T
    lateral /= np.linalg.norm(lateral)
    facing = np.cross([0., 0., 1.], lateral)
    arm = np.array([sum(lengths['arm'][side]) for _, side in relevant])
    shoulders = np.array([joints[16+side] for _, side in relevant])
    target = np.array([cad.nearest(shoulders[i:i+1], edge['surface']).closest_m[0]
                       for i, (edge, _) in enumerate(relevant)])
    if facing @ (target.mean(axis=0)-pivot) < 0:
        facing = -facing
    tilt_axis = np.cross([0., 0., 1.], facing)
    # The symmetric hip/knee model is an optimistic reach envelope, not a pose solver.
    lower_chain = max(sum(row[:2]) for row in lengths['leg'])
    drops = lower_chain*(1-np.cos(np.deg2rad(np.arange(0., KNEE_CAP_DEG+1, 5.)/2)))
    side_steps = (0., -.04, .04, -.08, .08) if len(relevant) == 1 else (0.,)
    configurations = np.array(list(product(np.arange(0., TORSO_CAP_DEG+1, 5.), drops, side_steps)))
    tilt, drop, side = configurations.T
    r = Rotation.from_rotvec(np.deg2rad(tilt)[:, None]*tilt_axis)
    offsets = pivot+side[:, None]*lateral-drop[:, None]*[0., 0., 1.]
    candidates = np.stack([r.apply(p-pivot)+offsets for p in shoulders], axis=1)
    distance = np.stack([cad.nearest(candidates[:, i], edge['surface']).distance_m
                         for i, (edge, _) in enumerate(relevant)], axis=1)
    deficit = (distance-arm).max(axis=1)
    move_cost = tilt + 200*drop + 100*np.abs(side)
    feasible = np.flatnonzero(deficit <= 0.)
    best = int(feasible[np.argmin(move_cost[feasible])]) if len(feasible) else int(deficit.argmin())
    return dict(initial_deficit_mm=float(deficit[0]*1000), best_deficit_mm=float(deficit[best]*1000),
                tilt_deg=float(tilt[best]), knee_cap_deg=KNEE_CAP_DEG, root_drop_mm=float(drop[best]*1000),
                lateral_shift_mm=float(side[best]*1000), mandatory=all(e['tier'] == 'mandatory_core' for e, _ in relevant))


def analyze(body, cad, q, t, contacts, spec: BoundarySpec):
    """Translate contacts without consulting reference poses or evaluation labels."""
    vertices, joints = decode(body, q, t)
    atlas = sample_atlas(body)
    sizes = _anatomy(body, atlas)
    edges = classify(contacts, spec.kind)
    kept, exempted, soft, reasons = [], [], [], []
    metrics = dict(target_dimensions_m=sizes, support_mode='declared')
    seat = next((e for e in edges if e['body_part'] == 'pelvis' and e['tier'] == 'mandatory_core'
                 and e['role'] == 'support' and e['surface'] in cad.regions), None)
    if seat:
        patch = vertices[seat['samples']]
        queries = cad.nearest(patch, seat['surface'])
        upward = queries.normal[:, 2] > .95
        if not upward.all():
            seat = None
        else:
            seat_z = float(queries.closest_m[upward, 2].min())
            hip = joints[1:3, 2]-patch[:, 2].min()
            metrics['seat_z_m'] = seat_z
            metrics['seat_hip_offset_m'] = hip.tolist()
    for edge in edges:
        part = edge['body_part']
        if edge['tier'] == 'soft_pose_prior':
            soft.append(edge)
        elif (seat and edge['tier'] == 'conditional_secondary' and edge['surface'] == 'ground'
              and part in {'left_sole', 'right_sole'} and edge['role'] in {'support', 'touch'}):
            side = int(part.startswith('right'))
            reach = seated_vertical_reach(sizes['leg'][side])
            if unreachable_ground(seat_z, hip[side], reach):
                exempted.append(dict(edge, reason='ground_unreachable'))
            else:
                kept.append(edge)
        else:
            kept.append(edge)
    if exempted:
        bearing = [e['body_part'] for e in kept if e['role'] == 'support']
        metrics['support_mode'] = 'seat_only' if bearing == ['pelvis'] else 'adapted'
        metrics['seated_thigh_descent_limit_deg'] = SEATED_THIGH_DESCENT_DEG
        metrics['seated_vertical_reach_m'] = [seated_vertical_reach(leg) for leg in sizes['leg']]

    if seat and spec.hip_walls:
        walls = _wall_channel(cad, spec.hip_walls)
        if walls is not None:
            gap, axis, lo, hi = walls
            other = [i for i in range(3) if i != axis]
            metrics['hip_channel_width_m'] = gap
            if np.all(joints[0, other] >= lo[other]) and np.all(joints[0, other] <= hi[other]):
                if gap+1.e-3 < sizes['hip_width']:
                    reasons.append('girth_clearance_fail')

    if spec.under_surface:
        labels = body.weights.numpy().argmax(axis=1)
        trunk = vertices[np.isin(labels, (0, 3, 6, 9, 12, 13, 14, 15, 22, 23, 24))]
        space = under_space(cad, spec.under_surface, trunk.min(axis=0), trunk.max(axis=0),
                            max(sizes['shoulder_width'], sizes['hip_width']))
        metrics['under'] = space
        if (space['contained_fraction'] < UNDER_FRACTION or space['underside_clearance_mm'] is None or
                space['underside_clearance_mm'] < 0.):
            reasons.append('under_containment_fail')
        elif not space['open_sides']:
            reasons.append('egress_unconfirmed')

    unlocked = ()
    weight = 1.
    if spec.kind in {'standing_brace', 'seated'}:
        brace = _brace_compensation(cad, kept, joints, sizes, q, body.model_to_chair.numpy())
        if brace:
            palms = [e for e in kept if e['body_part'] in {'left_palm', 'right_palm'} and
                     e['role'] != 'clearance' and e['surface'] in cad.regions]
            brace['largest_palm_center_gap_mm'] = 1000*max(
                float(cad.nearest(vertices[e['samples']].mean(axis=0, keepdims=True), e['surface']).distance_m[0])
                for e in palms)
            metrics['compensation'] = brace
            if spec.kind == 'standing_brace' and brace['mandatory'] and brace['best_deficit_mm'] > 50.:
                reasons.append('compensation_exceeded')
            elif brace['initial_deficit_mm'] > 0. or brace['largest_palm_center_gap_mm'] > 60.:
                unlocked = (1, 2, 3, 4, 5, 6, 9)
                weight = .35
    return BoundaryDecision(not reasons, tuple(reasons), tuple(kept), tuple(exempted), tuple(soft),
                            unlocked, weight, metrics)
