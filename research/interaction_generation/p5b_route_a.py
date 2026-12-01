"""Attach frozen image observations to a metric SMPL-X pose without labels."""

from itertools import combinations

import numpy as np
from scipy.spatial.transform import Rotation
import torch

from azimuth.fit import FittingInputs, initial_guess, optimize
from azimuth.geometry import Camera, reconstruct_joint

from .boundary_funnel import decode
from .pose_priors import relaxed_arm_pose
from .solver_core import sample_atlas
from .wholebody_orientation import _raw_observations, fit_orientation


COCO = {p: j for p, j in zip(range(5, 17), (16, 17, 18, 19, 20, 21, 1, 2, 4, 5, 7, 8), strict=True)}
POINT_NAMES = dict(zip(COCO, ('left_shoulder', 'right_shoulder', 'left_elbow', 'right_elbow',
                            'left_wrist', 'right_wrist', 'left_hip', 'right_hip',
                            'left_knee', 'right_knee', 'left_ankle', 'right_ankle'), strict=True))
LIMBS = {'left_forearm': (7, 9, 18, 20), 'right_forearm': (8, 10, 19, 21),
         'left_shin': (13, 15, 4, 7), 'right_shin': (14, 16, 5, 8)}


def read_camera(row):
    return Camera(row['id'], np.asarray(row['K']), np.asarray(row['R']), np.asarray(row['t']),
                  row['width'], row['height'])


def filtered(camera_rows, raw):
    observations = {}
    for camera in camera_rows:
        key = camera['id']
        data = raw.get(key)
        if data is None:
            observations[key] = None
            continue
        xy, scores, distal = _raw_observations(camera, data)
        scores = scores.copy()
        scores[:17] *= scores[:17] >= .30
        scores[17:] *= distal[17:]
        observations[key] = xy, scores, data[2]
    return observations


def triangulated(cameras, observations, point_ids=None):
    result = {}
    for point in range(133) if point_ids is None else point_ids:
        valid = [(c.id, observations[c.id]) for c in cameras if observations[c.id] is not None
                 and observations[c.id][1][point] > 0.]
        result[point] = reconstruct_joint(cameras, {key: row[0][point] for key, row in valid},
                                           observation_weights={key: row[1][point] for key, row in valid},
                                           min_parallax_deg=2.5, max_error_px=9.)
    return result


def limb_pairs(cameras, observations):
    """Only retain distinct triangulatable explanations of a single limb."""
    result = {}
    for name, (a, b, _, _) in LIMBS.items():
        candidates = []
        for pair in combinations(cameras, 2):
            hits = triangulated(pair, observations, (a, b))
            if any(hits[k]['point_m'] is None for k in (a, b)):
                continue
            vector = np.asarray(hits[b]['point_m'])-hits[a]['point_m']
            length = float(np.linalg.norm(vector))
            if not .12 <= length <= .63:
                continue
            ids = tuple(c.id for c in pair)
            weight = sum(float(observations[k][1][j]) for k in ids for j in (a, b))
            error = float(sum(hits[j]['rmse_px'] for j in (a, b)))
            candidates.append(dict(views=ids, unit=vector/length, score=weight-error/20., length_m=length))
        candidates.sort(key=lambda x: -x['score'])
        keep = []
        for candidate in candidates:
            if all(candidate['unit'] @ p['unit'] < np.cos(np.deg2rad(25.)) for p in keep):
                keep.append(candidate)
        visible = sum(v is not None and v[1][b] > 0 for v in observations.values())
        result[name] = dict(visible_views=int(visible), primary=keep[0] if keep else None,
                            alternatives=keep[1:3])
    return result


def primary_observations(cameras, observations, points, limb_routes):
    """Bind conflicting endpoints to one compatible camera pair for the primary fit."""
    seeded = {k: None if row is None else (row[0], row[1].copy(), row[2])
              for k, row in observations.items()}
    chosen = dict(points)
    for limb, route in limb_routes.items():
        if not route['alternatives']:
            continue
        primary = route['primary']['views']
        endpoints = LIMBS[limb][:2]
        for view, row in seeded.items():
            if row is not None and view not in primary:
                row[1][list(endpoints)] = 0.
        chosen.update(triangulated([c for c in cameras if c.id in primary], seeded, endpoints))
    return seeded, chosen


def body_seed(body, camera_rows, observations, points, action):
    cameras = list(map(read_camera, camera_rows))
    good = {p: points[p] for p in COCO if points[p]['point_m'] is not None}
    if len(good) < 4:
        return None, None, {'status': 'insufficient_body_triangulation', 'count': len(good)}
    mapping = {POINT_NAMES[p]: COCO[p] for p in good}
    views = {}
    for camera in cameras:
        row = observations[camera.id]
        views[camera.id] = {POINT_NAMES[p]: dict(valid=row is not None and row[1][p] > 0.,
                                                 pixel=None if row is None else row[0][p],
                                                 visibility=0. if row is None else float(row[1][p])) for p in good}
    inputs = FittingInputs.from_observations(cameras, {'views': views},
                  {POINT_NAMES[p]: good[p] for p in good}, mapping)
    native = body.model_to_chair.numpy()
    pose = np.zeros((55, 3), dtype=np.float32)
    if action in {'seated', 'squat', 'under'}:
        initial, _ = initial_guess(body, {POINT_NAMES[p]: good[p] for p in good}, mapping, native)
        pose = initial.numpy()
    else:
        for side in range(2):
            relaxed_arm_pose(pose, side, 0, body.hand_mean.numpy())
    for left, right in ((11, 12), (5, 6)):
        if left in good and right in good:
            observed = np.asarray(good[right]['point_m'])-good[left]['point_m']
            if np.linalg.norm(observed[:2]) > .08:
                neutral = joints_only(body, pose, np.zeros(3, dtype=np.float32))
                axis = neutral[COCO[right]]-neutral[COCO[left]]
                yaw = np.arctan2(observed[1], observed[0])-np.arctan2(axis[1], axis[0])
                pose[0] = Rotation.from_rotvec(native.T @ [0., 0., yaw]).as_rotvec()
                break
    rest = joints_only(body, pose, np.zeros(3, dtype=np.float32))
    estimated = np.asarray([row['point_m'] for row in good.values()])
    shift = native.T @ np.median(estimated-rest[[COCO[p] for p in good]], axis=0)
    q, t = optimize(body, inputs, torch.from_numpy(pose), torch.as_tensor(shift, dtype=torch.float32))
    coarse_q, coarse_t, orientation = fit_orientation(body, q.numpy(), t.numpy(), camera_rows, observations)
    return coarse_q, coarse_t, dict(status='fit', triangulated=len(good), wholebody=orientation)


def joints_only(body, q, t):
    with torch.inference_mode():
        _, joints = body(torch.as_tensor(q, dtype=torch.float32), torch.as_tensor(t, dtype=torch.float32), mesh=False)
    return joints.numpy()


def _root_region(action, region):
    if action == 'seated':
        return 'pelvis', region
    if action == 'squat':
        return 'left_sole', region
    return None


def retarget(source, target, q, t, cad, action, region, *, apply_cad=True):
    """Transfer bone rotations to target betas and retain the metric pelvis anchor."""
    axes = target.model_to_chair.numpy()
    original = joints_only(source, q, t)[0]
    q = q.copy()
    t = np.asarray(t+axes.T @ (original-joints_only(target, q, t)[0]), dtype=np.float32)
    adjustment = np.zeros(3)
    anchor = _root_region(action, region)
    if apply_cad and anchor and region in cad.regions:
        v, _ = decode(target, q, t)
        patch = v[sample_atlas(target)[anchor[0]]]
        sample = patch[patch[:, 2] <= np.quantile(patch[:, 2], .35)].mean(axis=0)
        hit = cad.nearest(sample[None], region)
        if hit.distance_m[0] <= .14 and hit.normal[0, 2] > .93:
            z = float(np.clip(hit.closest_m[0, 2]+.005-sample[2], -.065, .065))
            xy = np.clip(hit.closest_m[0, :2]-sample[:2], -.035, .035)
            adjustment = np.r_[xy, z]
            t += (axes.T @ adjustment).astype(np.float32)
    return q, t, dict(source_pelvis_m=original.tolist(), cad_root_delta_m=adjustment.tolist())


def aim_limb(body, q, t, limb, unit):
    """Change the distal direction about its proximal joint in the parent's frame."""
    _, _, joint, tip = LIMBS[limb]
    joints = joints_only(body, q, t)
    current = joints[tip]-joints[joint]
    current = current/np.linalg.norm(current)
    axis = np.cross(current, unit)
    norm = float(np.linalg.norm(axis))
    if norm < 1.e-8:
        return None
    angle = np.clip(np.arctan2(norm, current @ unit), 0, np.deg2rad(60.))
    axes = body.model_to_chair.numpy()
    world = Rotation.from_rotvec(axes.T @ (axis*(angle/norm)))
    chain, parent = [], joint
    while parent:
        parent = int(body.parents[parent-1])
        chain.append(parent)
    basis = Rotation.identity()
    for upstream in reversed(chain):
        basis *= Rotation.from_rotvec(np.asarray(q[upstream], dtype=float))
    result = q.copy()
    result[joint] = (basis.inv()*world*basis*Rotation.from_rotvec(np.asarray(q[joint], dtype=float))).as_rotvec()
    return result
