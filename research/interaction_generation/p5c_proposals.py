"""Fixed, development-only CAD proposals for the P5C offline benchmark."""

from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation

from .batch_proposals import _direction
from .boundary_funnel import BoundarySpec, _anatomy, decode
from .hand_seed import dress_hands
from .seeds import initial_poses


SEED = 1103
ASSETS = {
    'chair_side_panel_arm_dev': ('sit', 'lean_rest', 'armrest_single', 'armrest_double'),
    'chair_cross_plinth_noarm_dev': ('sit', 'lean_rest', 'backrest_rest', 'sit_asymmetric'),
    'bench_variant': ('bench_squat', 'bench_squat_deep', 'bench_squat_staggered', 'bench_squat_balance'),
    'table_variant': ('brace_single', 'brace_double', 'under_squat', 'under_prone'),
}
# Composite P2G length and girth basis offsets. Re-measured on the licensed model.
SHAPES = {'neutral': (0., 0., 0.), 'short_slender': (-1.25, -1.05, -.35),
          'tall_robust': (1.25, 1.05, .35)}
SIDES = ('left', 'right')


@dataclass(frozen=True)
class Slot:
    cad: str
    shape: str
    action: str
    variant: int

    @property
    def id(self):
        return f'{self.cad}__{self.shape}__{self.action}__{self.variant:02d}'


def schedule(cad, shape):
    rng = np.random.default_rng(SEED)
    return tuple(Slot(cad, shape, action, int(i))
                 for action in ASSETS[cad] for i in rng.permutation(8))


def _torso_perimeter(vertices, faces, height):
    edges = faces[:, ((0, 1), (1, 2), (2, 0))]
    above = vertices[:, 1] >= height
    cut = above[edges[:, :, 0]] != above[edges[:, :, 1]]
    keys, nodes = np.unique(np.sort(edges[cut], axis=1), axis=0, return_inverse=True)
    first, second = vertices[keys].transpose(1, 0, 2)
    fraction = (height-first[:, 1])/(second[:, 1]-first[:, 1])
    points = first+(second-first)*fraction[:, None]
    neighbors = [[] for _ in points]
    for u, v in nodes.reshape(-1, 2):
        neighbors[u].append(v)
        neighbors[v].append(u)
    if not neighbors or any(len(pair) != 2 for pair in neighbors):
        raise ValueError('Expected closed torso mesh sections.')
    remaining = set(range(len(points)))
    longest = 0.
    for start in range(len(points)):
        node, previous, perimeter = start, -1, 0.
        while node in remaining:
            remaining.remove(node)
            a, b = neighbors[node]
            following = b if a == previous else a
            perimeter += float(np.linalg.norm(points[node]-points[following]))
            previous, node = node, following
        longest = max(longest, perimeter)
    return 1000*longest


def measure(body, atlas):
    size = _anatomy(body, atlas)
    j = body.rest_joints.numpy()
    standing = body.template.numpy()
    pelvis, neck = j[[0, 12], 1]
    return dict(
        arm_length_mm=1000*np.mean([sum(chain[:2]) for chain in size['arm']]),
        leg_length_mm=1000*np.mean([sum(chain[:2]) for chain in size['leg']]),
        hip_clearance_width_mm=1000*size['hip_width'],
        lower_torso_girth_mm=_torso_perimeter(standing, body.faces, pelvis+.35*(neck-pelvis)),
        upper_torso_girth_mm=_torso_perimeter(standing, body.faces, pelvis+.64*(neck-pelvis)),
    )


def inner_walls(cad):
    """Find the inward-facing, parallel original side panels enclosing the seat."""
    seat = cad.triangles[list(cad.regions['seat'])].reshape(-1, 3)
    low, high = seat.min(axis=0), seat.max(axis=0)
    middle = (low[0]+high[0])/2
    tris = cad.triangles
    lo, hi = tris.min(axis=1), tris.max(axis=1)
    vertical = ((hi[:, 2] > high[2]+.02) & (lo[:, 2] <= high[2]+.18)
                & (hi[:, 1] > low[1]) & (lo[:, 1] < high[1]))
    regions = {}
    for side, sign in zip(SIDES, (1, -1), strict=True):
        ids = np.flatnonzero(vertical & (cad.normals[:, 0]*sign > .995)
                             & ((lo[:, 0]-middle)*sign < 0.))
        if not len(ids):
            raise ValueError('Could not bind original inward-facing chair panel.')
        plane = (lo[ids, 0]*sign).max()*sign
        regions[f'{side}_inner'] = ids[np.abs(lo[ids, 0]-plane) < 1.e-6].tolist()
    return regions


def _edge(atlas, part, surface, role='support'):
    return dict(body_part=part, surface=surface, role=role, samples=atlas[part].tolist())


def _under(body, cad, atlas, slot):
    """Seed genuine under-space poses using the actual table extent and model axes."""
    i = slot.variant
    rng = np.random.default_rng(SEED+i)
    table = cad.triangles[list(cad.regions['table_top'])].reshape(-1, 3)
    lo, hi = table.min(axis=0), table.max(axis=0)
    axes = body.model_to_chair.numpy()
    q, t = np.zeros((55, 3), dtype=np.float32), np.zeros(3, dtype=np.float32)
    prone = slot.action == 'under_prone'
    if prone:
        q[0, 0] = np.deg2rad(91.)
        q[16:18, 2] = np.deg2rad([74.+i, -74.-i])
    else:
        q[[1, 2], 0] = np.deg2rad(-109.-i)
        q[[4, 5], 0] = np.deg2rad(134.+i)
        q[[7, 8], 0] = np.deg2rad(-25.)
        q[[3, 6, 9], 0] = np.deg2rad(12.)
        q[16:18, 2] = np.deg2rad([66., -66.])
    yaw_deg = 90.+rng.uniform(-12., 12.) if prone else rng.uniform(-30., 30.)
    q[0] = (Rotation.from_rotvec(np.deg2rad(yaw_deg)*axes[2]) *
            Rotation.from_rotvec(q[0])).as_rotvec()
    vertices, _ = decode(body, q, t)
    labels = body.weights.numpy().argmax(axis=1)
    trunk = vertices[np.isin(labels, (0, 3, 6, 9, 12, 13, 14, 15, 22, 23, 24))]
    center = (trunk.min(axis=0)+trunk.max(axis=0))/2
    position = (lo+hi)/2
    # Include central and near-edge proposals, using the same fractions for all shapes.
    position[:2] += np.array([(-1)**i*.08, (-1)**(i//2)*(.05+.045*i)])*(hi-lo)[:2]
    translation = np.r_[position[:2]-center[:2], .0025-vertices[:, 2].min()]
    t = (translation @ axes).astype(np.float32)
    if prone:
        near_floor = (vertices[:, 2]-vertices[:, 2].min()) <= .018
        patch = np.flatnonzero(near_floor & np.isin(labels, (0, 3, 6, 9)))
        if not len(patch):
            patch = atlas['pelvis']
        graph = [_edge({'pelvis': patch}, 'pelvis', 'ground')]
    else:
        graph = [_edge(atlas, f'{side}_sole', 'ground') for side in SIDES]
    return q, t, graph, (), BoundarySpec('under', 'table_top')


def proposal(body, cad, atlas, slot):
    if slot.action.startswith('under_'):
        return _under(body, cad, atlas, slot)
    action, i = slot.action, slot.variant
    seated = slot.cad.startswith('chair_')
    squat = slot.cad == 'bench_variant'
    side = SIDES[i % 2]
    if seated:
        graph = [_edge(atlas, 'pelvis', 'seat')]
        graph.extend(_edge(atlas, f'{s}_sole', 'ground') for s in SIDES)
        if action in {'armrest_single', 'armrest_double'}:
            palms = SIDES if action == 'armrest_double' else (side,)
            graph.extend(_edge(atlas, f'{s}_palm', f'{s}_armrest', 'touch') for s in palms)
        if action == 'backrest_rest':
            graph.append(_edge(atlas, 'back', 'backrest', 'touch'))
        style = {'lean_rest': 26, 'sit_asymmetric': 11}.get(action, 4)
        spec = BoundarySpec('seated', hip_walls=('left_inner', 'right_inner')
                            if 'left_inner' in cad.regions else None)
    elif squat:
        graph = [_edge(atlas, f'{s}_sole', 'bench_top') for s in SIDES]
        style = {'bench_squat': 24, 'bench_squat_deep': 38, 'bench_squat_staggered': 26,
                 'bench_squat_balance': 19}[action]
        spec = BoundarySpec('squat')
    else:
        palms = SIDES if action == 'brace_double' else (side,)
        graph = [_edge(atlas, f'{s}_palm', 'table_top') for s in palms]
        style = 12 if action == 'brace_single' else 16
        spec = BoundarySpec('standing_brace')
    observations = [_direction('torso', style, up=True)]
    if action in {'sit_asymmetric', 'bench_squat_staggered', 'bench_squat_balance', 'lean_rest'}:
        observations.extend(_direction(f'{s}_forearm', angle) for s, angle in zip(
            (side, SIDES[1-i%2]), (62 if action != 'lean_rest' else 54, 17), strict=True))
    q, t = initial_poses(body, cad, graph, observations, max_starts=i+1, seat_clearance=seated)[i]
    q = dress_hands(body, cad, graph, dict(pose_observations=observations,
                    view_axes=[[0., 1., 0.], [0., 0., -1.]]), q, t, variant=i)
    if spec.kind == 'standing_brace':
        graph.extend(_edge(atlas, f'{s}_sole', 'ground') for s in SIDES)
    return q, t, graph, observations, spec


def action_group(action):
    return 'bench_squat' if action.startswith('bench_squat') else action


def macro_check(action, joints):
    """A template name alone never certifies lean, squat or prone intent."""
    torso = joints[12]-joints[0]
    up = torso/np.linalg.norm(torso)
    side = joints[2]-joints[1]
    facing = np.cross(up, side)
    facing /= np.linalg.norm(facing)
    heading = np.cross([0., 0., 1.], side)
    lean = np.rad2deg(np.arctan2(up@heading/max(np.linalg.norm(heading), 1.e-8), up[2]))
    thighs = joints[[4, 5]]-joints[[1, 2]]
    shins = joints[[7, 8]]-joints[[4, 5]]
    knee = np.rad2deg(np.arccos(np.clip(
        (thighs*shins).sum(axis=1)/(np.linalg.norm(thighs, axis=1)*np.linalg.norm(shins, axis=1)), -1., 1.)))
    ok = ((action != 'lean_rest' or lean >= 15.)
          and (action != 'under_prone' or (-.423 <= up[2] <= .423 and facing[2] < -.70))
          and (not (action.startswith('bench_squat') or action == 'under_squat') or min(knee) >= 45.))
    return bool(ok), dict(forward_lean_deg=float(lean), facing_up_cos=float(facing[2]),
                          knee_flex_deg=knee.tolist())
