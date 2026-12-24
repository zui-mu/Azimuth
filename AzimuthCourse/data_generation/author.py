"""Offline authoring subset adapted from Azimuth pilot_poses, build_lift_cases,
armrest_reference, support_surface_study, contact-readiness and unified-contact."""
from itertools import product,islice
from types import SimpleNamespace
import os
from pathlib import Path
import numpy as np
import torch
from azimuth.prediction.unified._core.body import BodyModel, MODEL_TO_CHAIR, JOINT_INDEX
from azimuth.prediction.unified._core.collision import _body_regions
from training.evaluation.regression_dev import assess_mesh, measure_palms, physical_pass, strict_score, make_context
SIGNS={'left':-1,'right':1}
NEUTRAL=Path(os.environ['R'])/'model/seated_pose.npz'
def tensors(builder,q,t):
    return (*builder.forward(q,t),q,t)

def score(row,v,j,body,handgeo,regions,faces,asset,gt):
    side=row['hand_action'].split('_')[0]
    return strict_score(SimpleNamespace(name='candidate', family='candidate',
        lift_side=None if row['foot_action']=='both_planted' else row['foot_action'].split('_')[0],rail_contact=[side==s for s in SIDES]),v,j,body,handgeo,regions,faces,asset,gt)


JOINT_COUNT = 55

POSE_SLICES = {
    "global_orient": slice(0, 1),
    "body_pose": slice(1, 22),
    "jaw_pose": slice(22, 23),
    "leye_pose": slice(23, 24),
    "reye_pose": slice(24, 25),
    "left_hand_pose": slice(25, 40),
    "right_hand_pose": slice(40, 55),
}

def load_pose(path):
    """Read a saved neutral SMPL-X pose and translation in native axes."""
    with np.load(path, allow_pickle=False) as archive:
        if np.any(archive["betas"]) or np.any(archive["expression"]):
            raise ValueError("Expected fixed neutral SMPL-X shape and expression.")
        if archive["use_pca"].item() or not archive["flat_hand_mean"].item():
            raise ValueError("Expected literal hand axis-angles without a PCA basis or mean offset.")
        if not np.array_equal(archive["model_to_chair"], MODEL_TO_CHAIR):
            raise ValueError("Unexpected model-to-chair axis conversion.")
        pose = np.empty((JOINT_COUNT, 3), dtype=np.float32)
        for name, indices in POSE_SLICES.items():
            pose[indices] = archive[name].reshape(pose[indices].shape)
        transl = np.array(archive["transl"], dtype=np.float32).reshape(3)
    if not np.isfinite(pose).all() or not np.isfinite(transl).all():
        raise ValueError("Pose and translation must be finite.")
    return pose, transl

def save_pose(path, pose, transl):
    """Write the neutral pose in the same format as the reference pose archive."""
    pose = np.asarray(pose, dtype=np.float32).reshape(JOINT_COUNT, 3)
    transl = np.asarray(transl, dtype=np.float32).reshape(1, 3)
    if not np.isfinite(pose).all() or not np.isfinite(transl).all():
        raise ValueError("Pose and translation must be finite.")
    np.savez(
        path,
        **{name: pose[indices].reshape(1, -1) for name, indices in POSE_SLICES.items()},
        transl=transl,
        betas=np.zeros((1, 10), dtype=np.float32),
        expression=np.zeros((1, 10), dtype=np.float32),
        model_to_chair=MODEL_TO_CHAIR,
        use_pca=False,
        flat_hand_mean=True,
    )

ROTATION_AXES = ((0, 2), (1, 0), (2, 0), (4, 0), (5, 0), (7, 0), (8, 0))

ANKLES = [JOINT_INDEX["left_ankle"], JOINT_INDEX["right_ankle"]]

MAX_GAP_MM = 5.0

TARGET_GAP_MM = 0.9

class PilotBuilder:
    """Make new poses while preserving buttock and bilateral foot contact."""

    def __init__(self, model, pose, translation, chair):
        self.model = model
        self.pose = pose
        self.translation = translation
        self.chair = chair
        self.regions = _body_regions(model.template)
        seat = self.chair["seat_contact"]
        self.seat_min = np.array([seat["x"][0], seat["y"][0]])
        self.seat_max = np.array([seat["x"][1], seat["y"][1]])
        self.pose_index = tuple(zip(*ROTATION_AXES))
        _, reference_joints = self.forward(pose, translation)
        self.ankle_depth = 1000 * reference_joints[ANKLES, 1]

    def forward(self, pose, translation):
        with torch.no_grad():
            vertices, joints = self.model(torch.from_numpy(pose), torch.from_numpy(translation))
        return vertices.numpy(), joints.numpy()

    def candidate(self, pose, translation, changes):
        pose, translation = pose.copy(), translation.copy()
        pose[self.pose_index] += np.deg2rad(changes[:7])
        translation[1] += changes[7] / 1000
        v, j = self.forward(pose, translation)
        return v, j, pose, translation

    def support_gaps(self, vertices):
        gaps = []
        seat = self.chair["seat_contact"]["z"]
        floor = self.chair["floor_z"]
        for regions in self.regions.values():
            points = vertices[regions["seat"]]
            in_seat = ((points[:, :2] >= self.seat_min) & (points[:, :2] <= self.seat_max)).all(axis=1)
            if not in_seat.any():
                return None
            gaps.append(points[in_seat, 2].min() - seat)
            gaps.extend(vertices[regions[name], 2].min() - floor for name in ("heel", "forefoot"))
        return np.array(gaps) * 1000

    def build(self, degrees, pelvis_mm, left_foot_mm, right_foot_mm, spread_deg, arm_pitch):
        pose, transl = self.pose.copy(), self.translation.copy()
        pose[[3, 6, 9], 0] += np.deg2rad(np.array([0.40, 0.35, 0.25]) * degrees)
        pose[[1, 2], 2] += np.deg2rad([spread_deg, -spread_deg])
        pose[[16, 17], 0] -= np.deg2rad(arm_pitch)
        transl[2] += pelvis_mm / 1000
        targets = np.r_[np.full(6, TARGET_GAP_MM),
                        self.ankle_depth + [left_foot_mm, right_foot_mm]]

        def residual(delta):
            v, j, _, _ = self.candidate(pose, transl, delta)
            gaps = self.support_gaps(v)
            if gaps is None:
                return np.full(8, 1000.)
            return np.r_[gaps, 1000 * j[ANKLES, 1]] - targets

        # Local damped least squares in degrees and millimetres. FD keeps the
        # contact definition identical to the measured gaps, including min changes.
        delta = np.zeros(8)
        increments = np.diag([0.04] * 7 + [0.08])
        for _ in range(28):
            errors = residual(delta)
            if np.abs(errors).max() < 0.08:
                break
            columns = np.stack([(residual(delta + step) - errors) / value
                                for step, value in zip(increments, increments.diagonal())], axis=1)
            update, *_ = np.linalg.lstsq(np.vstack([columns, 0.05 * np.eye(8)]),
                                        np.r_[-errors, np.zeros(8)], rcond=None)
            for scale in (1., 0.5, 0.25, 0.125):
                next_delta = delta + scale * np.clip(update, -5., 5.)
                if np.linalg.norm(residual(next_delta)) < np.linalg.norm(errors):
                    delta = next_delta
                    break
            else:
                break
        v, j, pose, transl = self.candidate(pose, transl, delta)
        report = assess_mesh(v, self.model.faces, self.chair, self.model.template)
        return v, j, pose, transl, report

    def validate(self, report):
        gaps = (*report["seat_gap_mm"].values(),
                *(gap for foot in report["feet_gap_mm"].values() for gap in foot.values()))
        return (
            all(gap is not None and 0 <= gap <= MAX_GAP_MM for gap in gaps)
            and not any(report["intersecting_triangles_by_component"].values())
            and not report["components_enclosed_by_human_mesh"]
            and report["maximum_sampled_penetration_mm"] <= 0.1
            and report["ground_penetration_mm"] <= 0.1
        )

def rodrigues(vector):
    angle = np.linalg.norm(vector)
    if angle < 1e-10:
        return np.eye(3)
    x, y, z = vector / angle
    skew = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + np.sin(angle)*skew + (1-np.cos(angle))*(skew@skew)

def fk(model, pose, translation):
    rotations = [rodrigues(pose[0])]
    positions = [model.rest_joints[0].numpy().astype(float)]
    offsets = model.joint_offsets.numpy()
    for i, parent in enumerate(model.parents, 1):
        positions.append(positions[parent] + rotations[parent] @ offsets[i-1])
        rotations.append(rotations[parent] @ rodrigues(pose[i]))
    return (np.array(positions) + translation) @ MODEL_TO_CHAIR.T

LEFT = 'left'

RIGHT = 'right'

LEG_CHAIN = {LEFT: (1, 4, 7, 10), RIGHT: (2, 5, 8, 11)}

def lift_leg(builder, reference, side, height, forward, heel_to_forefoot):
    _, neutral_joints, neutral_pose, translation = reference
    joints_to_rotate = list(LEG_CHAIN[side][:3])
    ankle = ANKLES[0 if side == LEFT else 1]
    regions = builder.regions[side]
    floor_z = builder.chair['floor_z']
    desired_gaps = [height + max(0., -heel_to_forefoot), height + max(0., heel_to_forefoot)]
    target = np.r_[desired_gaps, 1000 * neutral_joints[ankle, 1] + forward]

    def candidate(delta):
        pose = neutral_pose.copy()
        pose[joints_to_rotate, 0] += np.deg2rad(delta)
        vertices, joints = builder.forward(pose, translation)
        sole = [1000 * (vertices[regions[site], 2].min() - floor_z) for site in ('heel', 'forefoot')]
        return np.r_[sole, 1000 * joints[ankle, 1]] - target, (vertices, joints, pose, translation)

    # Fit only one hip/knee/ankle sagittal chain, in degrees, around the planted base.
    delta = np.zeros(3)
    increments = np.eye(3) * .05
    for _ in range(30):
        residual, fitted = candidate(delta)
        if np.abs(residual).max() < .08:
            return fitted, residual
        columns = np.stack([(candidate(delta + step)[0] - residual) / .05 for step in increments], axis=1)
        move, *_ = np.linalg.lstsq(np.vstack([columns, .04 * np.eye(3)]),
                                   np.r_[-residual, np.zeros(3)], rcond=None)
        for scale in (1., .5, .25, .125):
            proposal = delta + scale * np.clip(move, -5., 5.)
            if np.linalg.norm(candidate(proposal)[0]) < np.linalg.norm(residual):
                delta = proposal
                break
        else:
            break
    residual, fitted = candidate(delta)
    return fitted, residual

def unit(v):
    return v / np.linalg.norm(v)

def palm_regions(body):
    """Select three palmar surface patches of the fixed template near wrist/MCP joints."""
    rest = body.template.detach().cpu().numpy()
    joints = body.rest_joints.detach().cpu().numpy()
    result = {}
    for side, sign in SIGNS.items():
        wrist, index, pinky = (20,25,31) if side == "left" else (21,40,46)
        w, i, p = joints[[wrist, index, pinky]]
        targets = {"heel": w + .38 * (.18*i+.82*p-w),
                   "radial": w+.68*(.78*i+.22*p-w),
                   "ulnar": w+.70*(.22*i+.78*p-w)}
        result[side] = {}
        for name, xyz in targets.items():
            planar = np.linalg.norm(rest[:, [0,2]] - xyz[[0,2]], axis=1)
            nearby = np.flatnonzero((planar <= .023) & (-sign * rest[:,0] > .60))
            bottom_y = np.quantile(rest[nearby, 1], .12)
            score = planar[nearby]**2 + 2.0 * (rest[nearby,1]-bottom_y)**2
            result[side][name] = nearby[np.argsort(score)[:4]]
    return result

def global_rotations(body, pose):
    rotations = [rodrigues(pose[0])]
    for i,parent in enumerate(body.parents,1):
        rotations.append(rotations[parent] @ rodrigues(pose[i]))
    return rotations

def axis_angle(mat):
    angle = np.arccos(np.clip((np.trace(mat)-1.)/2., -1., 1.))
    skew = np.array([mat[2,1]-mat[1,2], mat[0,2]-mat[2,0], mat[1,0]-mat[0,1]])
    if angle < 1e-6:
        return .5 * skew
    if np.pi-angle < 1e-4:
        vals, vec = np.linalg.eigh((mat+mat.T)/2)
        axis = vec[:, np.argmax(vals)]
        return angle*(axis if axis@skew >= 0 else -axis)
    return (angle/(2*np.sin(angle))) * skew

def basis(first, second):
    a = unit(first)
    b = unit(second-a*(a@second))
    return np.stack((a,b,np.cross(a,b)),axis=1)

def place_arm(body, initial, translation, side, wrist_target, pitch=0., roll=0.):
    """Offline two-bone construction, native elbow hinge and independently oriented wrist."""
    pose = initial.copy()
    sign = SIGNS[side]
    shoulder,elbow,wrist = (16,18,20) if side=="left" else (17,19,21)
    rest = body.rest_joints.numpy().astype(float)
    upper = rest[elbow]-rest[shoulder]
    fore = rest[wrist]-rest[elbow]
    joints = fk(body,initial,translation)
    offset = wrist_target-joints[shoulder]
    distance = np.linalg.norm(offset)
    upper_len,fore_len = np.linalg.norm(upper),np.linalg.norm(fore)
    if not abs(upper_len-fore_len) < distance < upper_len+fore_len:
        raise ValueError("Unreachable wrist target")
    along = unit(offset)
    along_len = (upper_len**2+distance**2-fore_len**2)/(2*distance)
    bend = np.array([sign*.35,-1.,-.15])
    elbow_offset = along*along_len + np.sqrt(upper_len**2-along_len**2)*unit(bend-along*(along@bend))
    fore_target = offset-elbow_offset
    desired = unit(elbow_offset)@unit(fore_target)
    low, high = .015, 2.50
    for _ in range(32):
        angle = (low+high)/2
        rot = rodrigues(np.array([0.,sign*angle,0.]))
        if unit(upper) @ unit(rot@fore) > desired:
            low = angle
        else:
            high = angle
    pose[elbow] = [0.,sign*angle,0.]
    shoulder_global = MODEL_TO_CHAIR.T @ basis(elbow_offset,fore_target) @ basis(upper,rot@fore).T
    parent_global = global_rotations(body,initial)[body.parents[shoulder-1]]
    pose[shoulder] = axis_angle(parent_global.T@shoulder_global)
    # Both sets of fingers face forward, palm down, thumb toward the midline.
    orientation = np.array([[0.,0.,-sign],[-sign,0.,0.],[0.,1.,0.]])
    orientation = rodrigues(np.array([pitch,0.,0.])) @ rodrigues(np.array([0.,roll,0.])) @ orientation
    fore_global = shoulder_global @ rot
    pose[wrist] = axis_angle(fore_global.T @ MODEL_TO_CHAIR.T @ orientation)
    return pose

def mesh(body,q,t):
    with torch.no_grad():
        v,j = body(torch.from_numpy(q),torch.from_numpy(t))
    return v.numpy(), j.numpy()

def resting_pose(body,q,t,asset,side,regions):
    support = asset["armrests"][side]
    xx = np.mean(support["x"])
    hand_parts = np.flatnonzero(body.weights[:,20 if side=="left" else 21].numpy() > .015)
    for yy in (.073,.055,.082,.095):
        for pitch in (.10,.04,.18,-.06):
            for local_roll in (-.28,-.36,-.20,0.,.15):
                roll = -SIGNS[side] * local_roll
                wrist = np.array([xx,yy,support["z"]+.031])
                for _ in range(3):
                    out = place_arm(body,q,t,side,wrist,pitch,roll)
                    v,j = mesh(body,out,t)
                    part = v[hand_parts]
                    mask = ((abs(part[:,0]-xx) < .037) &
                            (part[:,1]>=support["y"][0]-.001) & (part[:,1] <= support["y"][1]+.002))
                    wrist[2] += support["z"] + .001 - part[mask,2].min()
                out = place_arm(body,q,t,side,wrist,pitch,roll)
                v,j = mesh(body,out,t)
                palm = measure_palms(v,asset,regions)[side]
                if not palm["contact"]:
                    continue
                geo = assess_mesh(v,body.faces,asset,body.template)
                if physical_pass(geo):
                    return out
    raise ValueError(f"No valid supported palm {side} {asset['id']}; last={palm}")

def vertical_gaps(points, tris):
    """Signed heights above the thigh surface under each query, in metres; NaN off footprint."""
    points = np.asarray(points)
    a = tris[:,0]
    e = tris[:,1]-a
    f = tris[:,2]-a
    denom = e[:,0]*f[:,1]-e[:,1]*f[:,0]
    keep = abs(denom)>1e-10
    a,e,f,denom = a[keep],e[keep],f[keep],denom[keep]
    lows = np.minimum(np.minimum(a[:,:2],a[:,:2]+e[:,:2]),a[:,:2]+f[:,:2])
    highs = np.maximum(np.maximum(a[:,:2],a[:,:2]+e[:,:2]),a[:,:2]+f[:,:2])
    gaps=np.full(len(points),np.nan)
    for start in range(0,len(points),128):
        block=points[start:start+128]
        xy=block[:,None,:2]
        pii,tii=np.where(((xy>=lows)&(xy<=highs)).all(2))
        dx=block[pii,:2]-a[tii,:2]
        p=(dx[:,0]*f[tii,1]-dx[:,1]*f[tii,0])/denom[tii]
        q=(e[tii,0]*dx[:,1]-e[tii,1]*dx[:,0])/denom[tii]
        valid=(p>=-1e-7)&(q>=-1e-7)&(p+q<=1+1e-7)
        h=a[tii,2]+p*e[tii,2]+q*f[tii,2]
        z=np.full(len(block),-np.inf)
        np.maximum.at(z,pii[valid],h[valid])
        found=np.isfinite(z)
        sub=gaps[start:start+len(block)]
        sub[found]=block[found,2]-z[found]
    return gaps

SIDES = ('left', 'right')

FEET = ('planted', *SIDES)

HANDS = ('rail', 'hover', 'thigh')

ARM_CHAIN = {'left': (16, 18, 20), 'right': (17, 19, 21)}

def in_rail_outline(points, rail):
    lo = [rail['x'][0], rail['y'][0]]
    hi = [rail['x'][1], rail['y'][1]]
    return ((points[:, :2] >= lo) & (points[:, :2] <= hi)).all(axis=1)

def hover_values(vertices, regions, handgeo, asset, side):
    rail = asset['armrests'][side]
    patches = np.stack([vertices[ids].mean(axis=0) for ids in regions[side].values()])
    surface = vertices[handgeo.hand[side]]
    inside = in_rail_outline(surface, rail)
    return dict(patches_inside=int(in_rail_outline(patches, rail).sum()),
                patch_gap_mm=((patches[:, 2] - rail['z']) * 1000.).tolist(),
                hand_vertices_inside_footprint=int(inside.sum()),
                min_hand_gap_mm=(float((surface[inside, 2].min() - rail['z']) * 1000.) if inside.any() else None))

def hover_pass(data):
    return (data['patches_inside'] == 3 and data['hand_vertices_inside_footprint'] > 0
            and all(25. <= gap <= 50. for gap in data['patch_gap_mm'])
            and 25. <= data['min_hand_gap_mm'] <= 50.)

def compose(base, arm_pose, leg_poses, side, foot):
    q = base.copy()
    arm = list(ARM_CHAIN[side])
    q[arm] = arm_pose[arm]
    if foot != 'planted':
        leg = list(LEG_CHAIN[foot])
        q[leg] = leg_poses[foot][leg]
    return q

def swivel_arm(body, pose, translation, side, angle):
    shoulder, elbow, wrist = ARM_CHAIN[side]
    rotations = global_rotations(body, pose)
    joints = fk(body, pose, translation)
    axis = unit(joints[wrist] - joints[shoulder])
    swivel = MODEL_TO_CHAIR.T @ rodrigues(axis * angle) @ MODEL_TO_CHAIR
    parent = rotations[body.parents[shoulder - 1]]
    output = pose.copy()
    output[shoulder] = axis_angle(parent.T @ swivel @ rotations[shoulder])
    output[wrist] = axis_angle((swivel @ rotations[elbow]).T @ rotations[wrist])
    return output

def thigh_candidates(body, base, t, side, regions, handgeo, leg_poses):
    sign = -1 if side == 'left' else 1
    for out in (.152, .143, .134, .125, .160, .116):
        for depth in (.112, .137, .153, .168, .090, .187):
            for pitch, roll in ((.07,.08), (.14,.25), (.14,0.), (-.1,0.), (.34,.25), (-.23,.08), (.19,.02), (-.15,-.18)):
                wrist = np.array([sign * out, depth, .17])
                for _ in range(5):
                    try:
                        q = place_arm(body, base, t, side, wrist, pitch, sign*roll)
                    except ValueError:
                        break
                    bounds = []
                    for foot in FEET:
                        vertices, _ = mesh(body, compose(base, q, leg_poses, side, foot), t)
                        triangles = vertices[handgeo.thigh[side]]
                        patches = np.stack([vertices[ids].mean(axis=0) for ids in regions[side].values()])
                        patch_gaps = 1000. * vertical_gaps(patches, triangles)
                        if np.isfinite(patch_gaps).sum() < 2:
                            break
                        hand_gaps = 1000. * vertical_gaps(vertices[handgeo.hand[side]], triangles)
                        if not np.isfinite(hand_gaps).any():
                            break
                        bounds.append((np.nanmin(patch_gaps), np.nanmin(hand_gaps)))
                    if len(bounds) != len(FEET):
                        break
                    low = max(2.0 - min(a for a, _ in bounds), .4 - min(b for _, b in bounds))
                    high = 8.5 - max(a for a, _ in bounds)
                    if low > high:
                        break
                    if low <= 0. <= high:
                        for swivel in (.65, .95, .35, 1.25, 0., -.45, -.8, -1.15, 1.5):
                            yield swivel_arm(body, q, t, side, sign * swivel)
                        break
                    wrist[2] += .001 * np.clip(.5 * (low + high), -20., 20.)

def check_pose(builder, regions, handgeo, faces, side, hand, foot, fitted):
    vertices, joints, q, t = fitted
    row = dict(id='candidate', family='candidate',
               hand_action=f'{side}_rail_contact' if hand == 'rail' else 'no_rail_contact',
               foot_action='both_planted' if foot == 'planted' else f'{foot}_lift')
    result = score(row, vertices, joints, builder.model, handgeo, regions, faces, builder.chair, joints)
    hover = hover_values(vertices, regions, handgeo, builder.chair, side) if hand == 'hover' else None
    support = {'rail': 'rail', 'hover': 'free', 'thigh': 'thigh'}[hand]
    other = SIDES[1 - SIDES.index(side)]
    palms = measure_palms(vertices, builder.chair, regions)
    feet = result['geometry']['feet_gap_mm']
    rail = builder.chair['armrests'][side]
    heel = vertices[regions[side]['heel']].mean(axis=0)
    thigh_center_x = joints[1 if side == 'left' else 2, 0]
    sign = -1 if side == 'left' else 1
    lateral_offset_mm = float(sign * (heel[0] - thigh_center_x) * 1000.)
    gap_to_rail_inside_edge_mm = float((min(abs(x) for x in rail['x']) - abs(heel[0])) * 1000.)
    gates = dict(
        project_joint_success=result['gates']['joint_success'],
        requested_hand_mode=result['hands'][side][support],
        unchanged_hand_is_free=result['hands'][other]['free'],
        hover_over_rail_at_25_to_50_mm=hover is None or hover_pass(hover),
        thigh_lateral=(hand != 'thigh' or (lateral_offset_mm >= 12. and 0. <= gap_to_rail_inside_edge_mm <= 100.)),
        foot_contact_and_height=all(
            20. <= min(regions.values()) <= 50. if key == foot else all(-.1 <= gap <= 5. for gap in regions.values())
            for key, regions in feet.items()),
        knees_under_135_degrees=bool((np.abs(np.rad2deg(q[[4, 5], 0])) < 135.).all()),
    )
    patch_centers = {key: vertices[indices].mean(axis=0)
                     for key, indices in regions[side].items()}
    gap_band = sum(bool(in_rail_outline(point[None], rail)[0] and
                        1. <= (point[2] - rail['z']) * 1000. <= 3.)
                   for point in patch_centers.values()) if hand == 'rail' else None
    return dict(passed=all(gates.values()), gates=gates, official_score=result, palms=palms,
                side=side, hand=hand, foot=foot, hover=hover, lateral_thigh_heel_offset_mm=lateral_offset_mm,
                inner_rail_edge_gap_mm=gap_to_rail_inside_edge_mm, rail_patches_in_1_to_3_mm=gap_band,
                palm_patch_centers_m={key: point.tolist() for key, point in patch_centers.items()})

def check_rows(builder, q, t, arm, leg_poses, side, mode, regions, handgeo, faces):
    rows = {}
    for foot in FEET:
        fitted = tensors(builder, compose(q, arm, leg_poses, side, foot), t)
        review = check_pose(builder, regions, handgeo, faces, side, mode, foot, fitted)
        rows[foot] = fitted, review
        if not review['passed']:
            return None, (mode, foot, [k for k, passed in review['gates'].items() if not passed],
                          review['official_score']['body_intersection_counts'], review['inner_rail_edge_gap_mm'])
    return rows, None

def hover_from_rail(p, qrail, body, q, t, side, asset, regions, handgeo):
    wrist = p.ARM_CHAIN[side][2]
    elbow = p.ARM_CHAIN[side][1]
    sign = -1 if side == 'left' else 1
    rail = asset['armrests'][side]
    _, joints = p.mesh(body, qrail, t)
    wrist_xyz = joints[wrist]
    native_rot = p.global_rotations(body, qrail)[wrist]
    rotations = ((0., 0., 0.), (.10, 0., 0.), (-.10, 0., 0.), (.21, 0., 0.), (-.21, 0., 0.),
                 (0., .15, 0.), (0., -.15, 0.), (.15, .15, 0.), (-.15, -.15, 0.),
                 (.28, -.15, .05), (-.28, .15, -.05), (.38, .0, .0), (-.35, .0, .0))
    translations = ((0., 0.), (0., -.016), (0., .012), (-.010, 0.), (.010, 0.),
                    (-.012, -.018), (.012, -.018), (0., -.032), (0., .025))
    for (pitch, roll, yaw), (dx, dy) in product(rotations, translations):
        xyz = wrist_xyz + np.array([sign * dx, dy, .027])
        rot = p.rodrigues(np.array([pitch, sign * roll, sign * yaw]))
        goal_native = p.MODEL_TO_CHAIR.T @ rot @ p.MODEL_TO_CHAIR @ native_rot
        for _ in range(3):
            try:
                pose = p.place_arm(body, q, t, side, xyz)
            except ValueError:
                break
            angle = p.global_rotations(body, pose)[elbow].T @ goal_native
            pose[wrist] = p.axis_angle(angle)
            verts, _ = p.mesh(body, pose, t)
            data = p.hover_values(verts, regions, handgeo, asset, side)
            gap = data['min_hand_gap_mm']
            if data['patches_inside'] != 3 or gap is None:
                break
            lower = 25.4 - min(gap, *data['patch_gap_mm'])
            upper = 49.6 - max(gap, *data['patch_gap_mm'])
            if lower > upper:
                break
            if lower <= 0. <= upper:
                for swivel in (0., .25, -.25):
                    candidate = pose if swivel == 0. else p.swivel_arm(body, pose, t, side, sign * swivel)
                    vertices, _ = p.mesh(body, candidate, t)
                    if (p.hover_pass(p.hover_values(vertices, regions, handgeo, asset, side)) and
                        p.physical_pass(p.assess_mesh(vertices, body.faces, asset, body.template))):
                        yield candidate
                break
            xyz[2] += .001 * .5 * (lower + upper)

def parts_mesh(boxes):
    vertices, faces = [], []
    order = ((3, 2, 1, 0), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7))
    for box in boxes:
        x, y, z = box['min']
        X, Y, Z = box['max']
        at = len(vertices)
        vertices.extend(((x, y, z), (X, y, z), (X, Y, z), (x, Y, z),
                         (x, y, Z), (X, y, Z), (X, Y, Z), (x, Y, Z)))
        faces.extend(tuple(at + i + 1 for i in face) for face in order)
    return vertices, faces

def author_base(p, body, asset, seed, attempt):
    rng = np.random.default_rng(np.random.SeedSequence([seed, attempt]))
    q, t = p.load_pose(NEUTRAL)
    width = .95 if attempt < 2 else .65
    body_mm = width * rng.uniform(-13., 13., 3)
    t += (np.array([body_mm[0], 0., .75]) @ body.model_to_chair.numpy()).astype(np.float32) / 1000.
    q[9, 1] += rng.uniform(-.085, .085) * width
    q[12, 2] += rng.uniform(-.04, .04) * width
    q[15, 1] += rng.uniform(-.17, .17)
    setup = p.PilotBuilder(body, q, t, asset)
    lean, spread = rng.uniform(1.5, 6.) * width, rng.uniform(-1.0, 1.1) * width
    fitted = setup.build(lean, body_mm[1], body_mm[2], -body_mm[2], spread, 0.)
    q, t = fitted[2:4]
    free_wrist = {}
    for side, sign in (('left', -1), ('right', 1)):
        target = np.array([sign * rng.uniform(.143, .163), rng.uniform(.395, .432), rng.uniform(.419, .463)])
        q = p.place_arm(body, q, t, side, target, pitch=rng.uniform(-.035, .10))
        free_wrist[side] = target.tolist()
    # Planted support must remain after arm pose blend shapes have been applied.
    settled = p.PilotBuilder(body, q, t, asset).build(0., 0., 0., 0., 0., 0.)
    q, t = settled[2:4]
    t += (np.asarray([0., 0., .00025]) @ body.model_to_chair.numpy()).astype(np.float32)
    return q, t, dict(body_mm=body_mm.tolist(), torso_lean_deg=lean, spread_deg=spread, free_wrist_m=free_wrist,
                     reference_lift_request_mm={side: float(rng.choice([21.,26.,35.])) for side in SIDES},
                     ankle_swing_preference=1 if rng.random() > .5 else -1)
