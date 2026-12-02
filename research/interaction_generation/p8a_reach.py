"""Deterministic, image-conditioned starts on a finite horizontal rectangular tabletop.

Furniture points and distances are in metres internally. q and t use native SMPL-X
axes. The wrist domain is conditional on this stance, hand frame and slide disk.
"""
import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from .hand_seed import (_ARMS, _PALM_CLEARANCE_M, _SUPPORT_FLEX_DEG, _apply_arm,
                        _direction, _hand_template, _perpendicular)
from .p5b_route_a import COCO, POINT_NAMES, read_camera
from .p6c_seeding import GROUND_GAP_M, SIDES, _align_feet
from .seeds import _LEGS, _fk
from .solver_core import SparseSkin


SLIDE_M = .080
LOO_SCALE_MM = 60.
EPS = 1.e-9
UP = np.array([0., 0., 1.])


def protocol():
    """JSON-only preregistration, including the exact ordered candidate matrix."""
    designs = []
    for band, tilt in enumerate((0., 12., 24., 36., 48., 60.)):
        for slot in range(4):
            a, b = (slot + band) % 4, (slot - band) % 4
            designs.append(dict(requested_tilt_deg=tilt, stance_per_side_mm=(-18, 0, 18, 34)[a],
                                foot_foreaft_mm=(-40, -12, 12, 36)[b],
                                pelvis_foreaft_mm=(-36, -10, 12, 35)[slot],
                                knee_preferred_deg=(12, 20, 28, 36)[b],
                                palm_foreaft_mm=(-42, -14, 14, 42)[a],
                                palm_outward_mm=(-16, 12, -8, 16)[b],
                                swivel_deg=(-32, -10, 12, 34)[slot]))
    return dict(version=1, designs=designs, slide_radius_m=SLIDE_M,
                elbow_flex_deg=list(_SUPPORT_FLEX_DEG), sole_gap_m=GROUND_GAP_M,
                palm_clearance_m=_PALM_CLEARANCE_M, ankle_image_shift_limit_leg_fraction=.07,
                tilt_definition='signed pelvis-to-neck angle from vertical in the hip heading plane',
                patch='finite rectangle intersect Euclidean disk about the image-derived palm XY; fixed palm frame',
                swivel='outward-positive about shoulder-to-target wrist ray, mirrored by side',
                loo=dict(scale_mm=LOO_SCALE_MM, missing_factor=.5,
                         rule='per joint 1/(1+(max finite omit-one drift / scale)^2); partial/missing capped at 0.5',
                         aggregation='detector confidence times LOO reliability, weighted mean native pixel error'),
                rank_key=['domain_failure', 'max_arm_shell_gap_mm', 'sparse_clearance_violation_mm',
                          'max_sole_gap_error_mm', 'max_palm_target_error_mm',
                          'weighted_reprojection_px_or_large', 'design_index'],
                domain_scope='both conditional wrist shells only; diagnostic, all 24 poses returned')


def _disk_points(lo, hi, center, radius, query):
    """Sufficient boundary/interior candidates for extrema of distance to query."""
    candidates = [np.clip(query, lo, hi), np.clip(center, lo, hi)]
    candidates.extend([x, y] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]))
    ray = _direction(query-center, [1., 0.])
    candidates.extend((center + radius*ray, center - radius*ray))
    for axis in (0, 1):
        other = 1-axis
        for edge in (lo[axis], hi[axis]):
            squared = radius**2 - (edge-center[axis])**2
            if squared < -1.e-15:
                continue
            span = np.sqrt(max(0., squared))
            for sign in (-1, 1):
                point = center.copy()
                point[axis], point[other] = edge, center[other] + sign*span
                candidates.append(point)
    points = np.asarray(candidates)
    inside = ((points >= lo-EPS) & (points <= hi+EPS)).all(axis=1)
    return points[inside & (np.linalg.norm(points-center, axis=1) <= radius+EPS)]


def _wrist_patch(lo, hi, anchor, radius, requested, height, shoulder, offset, lengths):
    """All vectors in orthonormal tabletop coordinates. offset = palm target minus wrist.

    The clipped disk is convex. Its continuous distance image is the full interval
    between extrema. A segment inside it constructs a witness at an intermediate
    radius, including when no corner lies in the elbow shell.
    """
    lo, hi, anchor, requested = (np.asarray(a, dtype=float) for a in (lo, hi, anchor, requested))
    a, b = lengths
    lower, upper = np.sqrt(a*a+b*b+2*a*b*np.cos(np.deg2rad(_SUPPORT_FLEX_DEG[::-1])))
    origin = shoulder + offset
    dz = height - origin[2]
    candidates = _disk_points(lo, hi, anchor, radius, origin[:2])
    record = dict(lengths_m=[float(a), float(b)], radius_min_m=float(lower), radius_max_m=float(upper),
                  distance_min_m=None, distance_max_m=None, shell_gap_mm=None,
                  anchor_xy_m=anchor.tolist(), requested_xy_m=requested.tolist())
    if not len(candidates):
        xy = np.clip(anchor, lo, hi)
        reason = 'empty_slide_patch'
    else:
        distances = np.hypot(np.linalg.norm(candidates-origin[:2], axis=1), dz)
        imin, imax = distances.argmin(), distances.argmax()
        near, far = distances[imin], distances[imax]
        record.update(distance_min_m=float(near), distance_max_m=float(far),
                      shell_gap_mm=1000*float(max(0., near-upper, lower-far)))
        if near > upper+EPS:
            reason, xy = 'entire_patch_too_far', candidates[imin]
        elif far < lower-EPS:
            reason, xy = 'entire_patch_too_close', candidates[imax]
        else:
            reason = 'shell_intersects_patch'
            preferred = _disk_points(lo, hi, anchor, radius, requested)
            xy = preferred[np.argmin(np.linalg.norm(preferred-requested, axis=1))]
            distance = np.hypot(np.linalg.norm(xy-origin[:2]), dz)
            if distance < lower-EPS or distance > upper+EPS:
                outward = distance < lower
                end = candidates[imax if outward else imin]
                boundary = lower if outward else upper
                low, high = 0., 1.
                for _ in range(40):
                    mid = (low+high)/2
                    d = np.hypot(np.linalg.norm(xy+mid*(end-xy)-origin[:2]), dz)
                    if (d < boundary) == outward:
                        low = mid
                    else:
                        high = mid
                xy = xy + high*(end-xy)
    landing = np.r_[xy, height]
    wrist = landing - offset
    d = np.linalg.norm(wrist-shoulder)
    record.update(feasible=reason=='shell_intersects_patch', reason=reason,
                  selection_move_mm=float(1000*np.linalg.norm(xy-requested)),
                  slide_mm=float(1000*np.linalg.norm(xy-anchor)),
                  slide_excess_mm=1000*max(0., float(np.linalg.norm(xy-anchor)-radius)),
                  wrist_distance_before_ik_m=float(d), radial_clamp_mm=1000*float(abs(d-np.clip(d, lower, upper))),
                  target_lower_margin_m=float(d-lower),target_upper_margin_m=float(upper-d),
                  near_penalty_mm=1000*float(max(0.,lower-d)),far_penalty_mm=1000*float(max(0.,d-upper)))
    return landing, record


def _table_frame(cad, region):
    triangles = cad.triangles[list(cad.regions[region])]
    xyz = triangles.reshape(-1, 3)
    xy = np.unique(xyz[:, :2], axis=0)
    hull = ConvexHull(xy)
    corners = xy[hull.vertices]
    if len(corners) != 4 or np.ptp(xyz[:, 2]) > 1.e-6:
        raise ValueError('P8A requires a horizontal rectangular contact region.')
    edge = corners[1] - corners[0]
    u = np.r_[edge/np.linalg.norm(edge), 0.]
    basis = np.column_stack((u, np.cross(UP, u), UP))
    rect = xyz @ basis
    lo, hi = rect[:, :2].min(axis=0), rect[:, :2].max(axis=0)
    area = np.prod(hi-lo)
    surface_area = np.linalg.norm(np.cross(triangles[:, 1]-triangles[:, 0],
                                           triangles[:, 2]-triangles[:, 0]), axis=1).sum()/2
    if not np.allclose([hull.volume, surface_area], area, rtol=1.e-6, atol=1.e-10):
        raise ValueError('Contact triangles must cover the rectangular tabletop.')
    return basis, lo, hi, float(xyz[0, 2])


def _frames(body, q, t):
    rest = body.rest_joints.numpy()
    axes = body.model_to_chair.numpy()
    local = Rotation.from_rotvec(q).as_matrix()
    local[0] = axes @ local[0]
    return _fk(rest.astype(float), body.parents, local, axes @ (rest[0]+t))


def _tilt(joints, forward):
    torso = joints[12]-joints[0]
    return float(np.rad2deg(np.arctan2(torso @ forward, torso[2])))


def _loo(entry, view_ids):
    raw = entry.get('leave_one_out_drift_mm', {})
    drift = {v: (float(raw[v]) if raw.get(v) is not None and np.isfinite(raw[v]) else None) for v in view_ids}
    valid = [d for d in drift.values() if d is not None]
    complete = len(valid) == len(view_ids) == 3
    factor = 1./(1.+(max(valid, default=0.)/LOO_SCALE_MM)**2)
    return dict(drift_mm=drift, complete=complete, reliability=float(factor if complete else min(.5, factor)))


def _view_errors(joints, cameras, observations, loo):
    residuals = {}
    numerator = denominator = 0.
    ids = np.array(list(COCO))
    for c in cameras:
        obs = observations.get(c.id)
        row = {}
        if obs is not None:
            xyz = joints[list(COCO.values())] @ c.R.T + c.t
            good = (xyz[:, 2] > .05) & (np.asarray(obs[1])[ids] > 0.)
            for i in np.flatnonzero(good):
                idx = ids[i]
                uv = c.K @ xyz[i]
                error = float(np.linalg.norm(uv[:2]/uv[2]-obs[0][idx]))
                if not np.isfinite(error):
                    continue
                name = POINT_NAMES[idx]
                weight = float(obs[1][idx]) * loo[name]['reliability']
                numerator += error*weight
                denominator += weight
                row[name] = error
        residuals[c.id] = row
    return residuals, (float(numerator/denominator) if denominator else None)


def _observed_point(points, index, fallback):
    value = points.get(index, {}).get('point_m')
    return np.array(fallback if value is None else value, dtype=float)


def _grounded_pool(body, q, t, points, designs, right, forward, soles):
    """Use P6C's flat-foot hinge IK and correct both planted skins in batches."""
    axes = body.model_to_chair.numpy().astype(float)
    rest = body.rest_joints.numpy().astype(float)
    template = body.template.numpy()
    weights = body.weights.numpy()
    _, source = _frames(body, q, t)
    heading = np.column_stack((right, forward, UP))
    foot_frame = heading @ axes
    ankles = source[[7, 8]].copy()
    foot_ids = []
    for i, (hip, knee, ankle, toe) in enumerate(_LEGS):
        vertices = np.flatnonzero(weights[:, ankle]+weights[:, toe] > .5)
        levels = (template[vertices]-rest[ankle]) @ foot_frame[2]
        ankles[i, 2] = GROUND_GAP_M-levels.min()
        foot_ids.append(np.union1d(sole := soles[i], vertices[levels <= levels.min()+.018]))
        move = _observed_point(points, 15+i, ankles[i])[:2]-ankles[i, :2]
        leg_m = np.linalg.norm(np.diff(rest[[hip,knee,ankle]], axis=0), axis=1).sum()
        ankles[i, :2] += move * min(1., .07*leg_m/max(EPS, np.linalg.norm(move)))

    ids = np.unique(np.concatenate(foot_ids))
    skin = SparseSkin(body, ids)
    sample = [np.searchsorted(ids, part) for part in foot_ids]
    poses, translations, targets, sources = [], [], [], []
    for design in designs:
        pose, trans = q.copy(), t.copy()
        feet = ankles + .001*design['foot_foreaft_mm']*forward
        feet += np.array([[-1.], [1.]])*.001*design['stance_per_side_mm']*right
        target_angle = np.deg2rad(design['requested_tilt_deg']-_tilt(source, forward))
        pitch = Rotation.from_rotvec(-target_angle * (axes.T @ right))
        pose[0] = (pitch*Rotation.from_rotvec(pose[0])).as_rotvec()
        trans += axes.T @ (.001*design['pelvis_foreaft_mm']*forward)
        _, joints = _frames(body, pose, trans)
        heights = []
        for i, (hip,knee,ankle,_) in enumerate(_LEGS):
            thigh, shin = np.diff(rest[[hip,knee,ankle]], axis=0)
            flex = Rotation.from_euler('x', design['knee_preferred_deg'], degrees=True)
            length = np.linalg.norm(thigh+flex.apply(shin))
            horizontal = np.linalg.norm(feet[i,:2]-joints[hip,:2])
            heights.append(feet[i,2]+np.sqrt(max(0., length**2-horizontal**2))-joints[hip,2])
        dz = min(heights)
        trans += axes.T @ (dz*UP)
        joints[:,2] += dz
        poses.append(pose)
        translations.append(trans)
        targets.append(feet)
        sources.append(joints)
    for attempt in range(3):
        for pose, joints, feet in zip(poses, sources, targets, strict=True):
            _align_feet(body, pose, joints, rest, feet, foot_frame, axes)
        if attempt == 2:
            break
        vertices, _ = skin.evaluate(poses, translations)
        error = np.column_stack([GROUND_GAP_M-vertices[:, side, 2].min(axis=1) for side in sample])
        if np.abs(error).max() < .0002:
            break
        for feet, dz in zip(targets, error, strict=True):
            feet[:,2] += dz
    return poses, translations, targets, foot_ids


def _arm_pose(body, pose, frames, joints, rest, i, hand, rotation, wrist, forward, right,
              swivel, points, loo):
    shoulder, elbow, end = _ARMS[i]
    sign = 2*i-1
    ray = _direction(wrist-joints[shoulder], forward)
    geometric = .6*sign*right + .25*forward - .5*UP
    geometric -= (geometric @ ray)*ray
    pole = _direction(geometric, _perpendicular(ray))
    rows = [points.get(k+i,{}) for k in (5,7,9)]
    if all(r.get('point_m') is not None for r in rows):
        views = set.intersection(*(set(r.get('support') or ()) for r in rows))
        if len(views) >= 2:
            observed = np.subtract(rows[1]['point_m'], rows[0]['point_m'])
            observed -= (observed @ ray)*ray
            weight = .65*min(loo[POINT_NAMES[k+i]]['reliability'] for k in (5,7,9))
            pole = _direction((1-weight)*pole + weight*_direction(observed, pole), pole)
    axis = sign*ray
    swivel_pole = Rotation.from_rotvec(np.deg2rad(swivel)*axis).apply(pole)
    start = 25+15*i
    pose[start:start+15] = hand.finger_rotvecs
    _apply_arm(pose, _ARMS[i], frames[body.parents[shoulder-1]], rest, joints[shoulder],
               wrist, swivel_pole, rotation, True)
    return pole, axis


def propose(body, cad, q, t, graph, points, cameras, observations, consistency):
    """Return all 24 (native float32 q, native float32 t, JSON features) in design order."""
    q, t = np.asarray(q, np.float32), np.asarray(t, np.float32)
    points = {int(k):dict(v,point_m=np.asarray(v['point_m'],dtype=float))
              if v.get('point_m') is not None else v for k,v in points.items()}
    cameras = [read_camera(c) if isinstance(c, dict) else c for c in cameras]
    observations = {key: None if row is None else (np.asarray(row[0], dtype=float),
                                                   np.asarray(row[1], dtype=float))
                    for key,row in observations.items()}
    view_ids = [c.id for c in cameras]
    loo = {name:_loo((consistency or {}).get(name, {}),view_ids) for name in POINT_NAMES.values()}
    contacts = {edge['body_part']:edge for edge in graph}
    palms = [contacts[s+'_palm'] for s in SIDES]
    soles = [contacts[s+'_sole'] for s in SIDES]
    if any(edge['surface'] != 'ground' or edge['role'] != 'support' for edge in soles):
        raise ValueError('P8A requires two declared ground support soles.')
    if palms[0]['surface'] != palms[1]['surface'] or any(p['role'] != 'support' for p in palms):
        raise ValueError('P8A requires bilateral support on one tabletop.')
    basis, lo, hi, height = _table_frame(cad, palms[0]['surface'])
    rest = body.rest_joints.numpy().astype(float)
    _, source = _frames(body, q, t)
    across = source[2]-source[1]
    right = _direction(np.r_[across[:2], 0.], [1.,0.,0.])
    forward = np.cross(UP, right)
    designs = protocol()['designs']
    poses, ts, ankles, foot_ids = _grounded_pool(body, q, t, points, designs, right, forward,
                                                 [np.asarray(e['samples'],int) for e in soles])
    hands = [_hand_template(body, rest, i, e['samples']) for i,e in enumerate(palms)]
    hand_rot = [np.column_stack((forward,np.cross(-UP,forward),-UP)) @ h.basis.T for h in hands]
    offsets = np.array([r@h.centroid_from_wrist-_PALM_CLEARANCE_M*UP for r,h in zip(hand_rot,hands)])
    anchors = [_observed_point(points, 9+i, source[20+i])+offsets[i] for i in range(2)]
    arm_lengths = [np.linalg.norm(np.diff(rest[list(arm)],axis=0),axis=1) for arm in _ARMS]

    # The footprint and pose-corrective pad centroid are measured on the actual output skin.
    pad_ids = [h.indices[h.pads] for h in hands]
    guard_ids = []
    for h in hands:
        # Include distributed hand surface and selected forearm samples.
        guard_ids.append(h.indices[np.linspace(0,len(h.indices)-1,min(160,len(h.indices)),dtype=int)])
    ids = np.unique(np.concatenate(foot_ids+pad_ids+guard_ids))
    skin = SparseSkin(body, ids)
    feet, pads, guards = ([np.searchsorted(ids,part) for part in group]
                          for group in (foot_ids, pad_ids, guard_ids))
    effective_offsets = np.broadcast_to(offsets, (len(poses),2,3)).copy()
    receipts = []
    for attempt in range(2):
        receipts = []
        for n,(design,pose,trans) in enumerate(zip(designs,poses,ts,strict=True)):
            frames,joints = _frames(body, pose, trans)
            arms = {}
            for i,side in enumerate(SIDES):
                shoulder = joints[16+i]
                offset = effective_offsets[n,i]
                requested = anchors[i] + .001*(design['palm_foreaft_mm']*forward +
                                                (2*i-1)*design['palm_outward_mm']*right)
                landing, arm = _wrist_patch(lo,hi,(anchors[i]@basis)[:2],SLIDE_M,(requested@basis)[:2],
                                            height,shoulder@basis,offset@basis,arm_lengths[i])
                landing = basis @ landing
                wrist = landing-offset
                pole,axis = _arm_pose(body,pose,frames,joints,rest,i,hands[i],hand_rot[i],wrist,forward,
                                      right,design['swivel_deg'],points,loo)
                arm.update(target_wrist_m=wrist.tolist(), palm_surface_target_m=landing.tolist(),
                           wrist_to_target_palm_offset_m=offset.tolist(), anchor_world_m=anchors[i].tolist(),
                           pole_before_swivel=pole.tolist(), swivel_axis=axis.tolist())
                arms[side] = arm
            receipts.append(arms)
        vertices,joints_batch = skin.evaluate(poses,ts)
        if attempt == 0:
            for i in range(2):
                effective_offsets[:,i] = vertices[:,pads[i]].mean(axis=1)-joints_batch[:,20+i]-_PALM_CLEARANCE_M*UP

    result = []
    for n,(design,pose,trans,arms,vertices,joints) in enumerate(
            zip(designs,poses,ts,receipts,vertices,joints_batch,strict=True)):
        foot_evidence, clearance = {}, {}
        for i,side in enumerate(SIDES):
            arm = arms[side]
            shoulder,elbow,wrist = joints[list(_ARMS[i])]
            ray = _direction(wrist-shoulder, forward)
            upper = _direction(elbow-shoulder, -UP)
            lower = _direction(wrist-elbow, -UP)
            bend = _direction(upper-(upper@ray)*ray, _perpendicular(ray))
            pole = np.array(arm['pole_before_swivel'])
            actual_swivel = np.arctan2(np.cross(pole,bend)@arm['swivel_axis'], pole@bend)
            palm = vertices[pads[i]].mean(axis=0)
            target = np.array(arm['palm_surface_target_m']) + _PALM_CLEARANCE_M*UP
            distance = float(np.linalg.norm(wrist-shoulder))
            arm.update(actual_wrist_m=wrist.tolist(), actual_palm_centroid_m=palm.tolist(),
                       actual_shoulder_wrist_distance_m=distance,
                       actual_lower_margin_m=distance-arm['radius_min_m'],
                       actual_upper_margin_m=arm['radius_max_m']-distance,
                       actual_wrist_clamp_mm=1000*float(np.linalg.norm(wrist-arm['target_wrist_m'])),
                       actual_elbow_flex_deg=float(np.rad2deg(np.arccos(np.clip(upper@lower,-1,1)))),
                       actual_swivel_deg=float(np.rad2deg(actual_swivel)),
                       palm_target_error_mm=1000*float(np.linalg.norm(palm-target)))
            foot = vertices[feet[i]]
            # Fit the ground-side rest skin only. A whole-foot plane includes the instep.
            rest_z = body.template.numpy()[foot_ids[i]] @ body.model_to_chair.numpy()[2]
            basal = foot[rest_z <= rest_z.min()+.005]
            normal = np.linalg.svd(basal-basal.mean(axis=0),full_matrices=False)[2][-1]
            foot_evidence[side] = dict(min_z_mm=1000*float(foot[:,2].min()),
                sole_cant_deg=float(np.rad2deg(np.arccos(np.clip(abs(normal[2]),0.,1.)))),
                ankle_target_m=ankles[n][i].tolist(),actual_ankle_m=joints[7+i].tolist(),
                ankle_clamp_mm=1000*float(np.linalg.norm(joints[7+i]-ankles[n][i])))
            samples = vertices[guards[i]] @ basis
            inside = ((samples[:,:2] >= lo) & (samples[:,:2] <= hi)).all(axis=1)
            torso = joints[12]-joints[0]
            closest = joints[0]+np.clip((elbow-joints[0])@torso/(torso@torso),0.,1.)*torso
            clearance[side] = dict(table_sample_count=int(inside.sum()),
                min_hand_forearm_above_table_mm=1000*float(samples[inside,2].min()-height) if inside.any() else None,
                elbow_torso_axis_mm=1000*float(np.linalg.norm(elbow-closest)))
        domain = all(arm['feasible'] for arm in arms.values())
        reason = [s+':'+arm['reason'] for s,arm in arms.items() if not arm['feasible']]
        gaps = [max(arm['shell_gap_mm'] or 0.,arm['slide_excess_mm']) for arm in arms.values()]
        penetration = max(max(0., -(c['min_hand_forearm_above_table_mm'] or 0.)) for c in clearance.values())
        ground_error = max(abs(f['min_z_mm']-1000*GROUND_GAP_M) for f in foot_evidence.values())
        pixels,mean_px = _view_errors(joints,cameras,observations,loo)
        rank = [int(not domain),max(gaps),penetration,ground_error,
                max(arm['palm_target_error_mm'] for arm in arms.values()),mean_px if mean_px is not None else 1.e9,n]
        features = dict(design_index=n,design=design,requested_tilt_deg=design['requested_tilt_deg'],
                        actual_tilt_deg=_tilt(joints,forward),domain_admissible=domain,
                        domain_reason=','.join(reason) if reason else 'both_shells_intersect',
                        arms=arms,feet=foot_evidence,clearance=clearance,view_residuals_px=pixels,
                        loo=loo,weighted_reprojection_px=mean_px,rank_key=rank)
        result.append((pose,trans,features))
    return result
