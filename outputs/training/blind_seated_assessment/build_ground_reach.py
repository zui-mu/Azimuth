"""Generate and verify eight new seated reference poses before any inference."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch

from azimuth.body import BodyModel, JOINT_INDEX, load_pose, save_pose
from azimuth.collision import assess_mesh
from azimuth.expanded_poses import EVAL_JOINTS, clearance_screen, fit_arm, sanity
from azimuth.pilot_poses import PilotBuilder


# Seed mutations use degrees for rotations, millimetres for displacements.
# The arm vectors are expressed in chair coordinates, X right, Y forward, Z up.
# Each arm tuple contains upper-arm direction, flexion, and elbow bend direction.
CONTROLS = {
    'ground_01': {'support': (1.5, -2, 17, -26, 1.5), 'head': (-3, 4),
                  'left': ((-.125, .090, -.280), 61., (.10, 1., .24)),
                  'right': ((.140, .073, -.290), 73., (-.36, 1., .15))},
    'ground_02': {'support': (9.5, 5, -46, 11, 2.25), 'head': (0, -9),
                  'left': ((-.145, .038, -.270), 84., (.38, 1., .21)),
                  'right': ((.172, .082, -.280), 58., (-.17, 1., .28))},
    'ground_03': {'support': (6.5, 8, 45, 28, 3.5), 'head': (3, 12),
                  'left': ((-.179, .095, -.290), 68., (.57, 1., .30)),
                  'right': ((.130, .070, -.288), 87., (-.19, 1., .39))},
    'ground_04': {'support': (12.5, 3, -12, -39, 0.6), 'head': (-5, -5),
                  'left': ((-.128, .092, -.265), 47., (.22, 1., .17)),
                  'right': ((.149, .049, -.300), 64., (-.67, 1., .19))},
    'reach_01': {'support': (20.5, 10, -35, 37, 1.1), 'head': (-2, 5), 'reach_side':'left',
                 'left': ((-.089, .320, -.148), 26., (0., .75, 1.)),
                 'right': ((.134, .051, -.279), 73., (-.24, 1., .17))},
    'reach_02': {'support': (28., 16, 15, -26, 2.6), 'head': (4, -6), 'reach_side':'right',
                 'left': ((-.152, .053, -.284), 42., (.42, 1., .26)),
                 'right': ((.128, .273, -.239), 28., (0., .86, 1.))},
    'reach_03': {'support': (17., 6, 41, 18, 1.9), 'head': (-6, -10), 'reach_side':'right',
                 'left': ((-.133, .068, -.295), 61., (.31, 1., .24)),
                 'right': ((.134, .323, .014), 24., (-.13, .72, 1.))},
    'reach_04': {'support': (32., 12, -9, 31, 2.8), 'head': (6, 12), 'reach_side':'left',
                 'left': ((-.128, .305, -.212), 29., (.17, .77, 1.)),
                 'right': ((.147, .066, -.275), 54., (-.25, 1., .21))},
}
SIDE_NAMES = ('left', 'right')
CONTACT_TOLERANCE_MM = .1
CONTACT_GAP_MM = 5.


def with_clearance(arm, side, outward_mm, forward_mm):
    direction, flex, bend = arm
    direction = np.array(direction, dtype=float)
    direction[0] += (-1 if side == 'left' else 1) * outward_mm / 1000
    direction[1] += forward_mm / 1000
    return direction, flex, np.array(bend)


def existing_joints(project):
    catalog_path = project/'data/training/multiview_poses_v1/manifest.json'
    catalog = json.loads(catalog_path.read_text(encoding='utf-8'))
    ids, rows = [], []
    for identifier, source in catalog['pose_files'].items():
        ids.append(identifier)
        with np.load(project/source['geometry'], allow_pickle=False) as geometry:
            rows.append(geometry['joints_m'][EVAL_JOINTS])
    return ids, np.stack(rows)


def contact_labels(geometry):
    def active(gap):
        return gap is not None and -CONTACT_TOLERANCE_MM <= gap <= CONTACT_GAP_MM

    return {'seat':{side:active(gap) for side, gap in geometry['seat_gap_mm'].items()},
            'feet':{side:{part:active(gap) for part, gap in sites.items()}
                    for side, sites in geometry['feet_gap_mm'].items()}}


def fit_case(model, builder, reference, identifier, controls):
    support = tuple(controls['support'])
    for scale in (1., .86, .72, .58):
        applied_support = tuple(value * scale for value in support)
        v, joints, seed_q, seed_t, report = builder.build(*applied_support, 0.)
        if builder.validate(report):
            break
    else:
        raise RuntimeError(f'{identifier} lower-body support failed before arm fitting: {report}')
    pitch, yaw = np.deg2rad(controls['head'])
    seed_q[12, 1] += yaw * .40
    seed_q[15, 1] += yaw * .60
    seed_q[15, 0] += pitch
    for outward_mm, forward_mm in ((0., 0.), (24., 18.), (36., 34.), (52., 45.)):
        q, t = seed_q.copy(), seed_t.copy()
        solved = {side:fit_arm(model, q, t, side, *with_clearance(controls[side], side, outward_mm, forward_mm))
                  for side in SIDE_NAMES}
        # Pose correctives can move the bottom of the shoes even though the arm
        # kinematic chain is separate from the legs. Refit contact after both arms.
        settle = PilotBuilder(model, q, t, builder.chair)
        v, joints, q, t, _ = settle.build(0., 0., 0., 0., 0., 0.)
        report = assess_mesh(v, model.faces, builder.chair, model.template)
        screening = clearance_screen(model, v)
        anatomy = sanity(model, q, t, v, joints, reference)
        contact = contact_labels(report)
        arm_forward = {}
        arm_vertical = {}
        for side in SIDE_NAMES:
            wrist = JOINT_INDEX[f'{side}_wrist']; shoulder = JOINT_INDEX[f'{side}_shoulder']
            vector = (joints[wrist] - joints[shoulder]) * 1000
            arm_forward[side] = float(vector[1]); arm_vertical[side] = float(vector[2])
        reach_pass = (identifier.startswith('ground') or
                      arm_forward[controls['reach_side']] > 335. and
                      arm_forward[controls['reach_side']] - arm_forward[
                          SIDE_NAMES[1 - SIDE_NAMES.index(controls['reach_side'])]] > 140.)
        # The hand-authored directions are soft design guides. Reaching targets
        # allow modest mismatch with independent directions while the pose remains
        # on the exact SMPL-X bone chain and all measured geometry gates still pass.
        arm_design_tolerance_mm = 12. if identifier.startswith('reach') else 3.
        accepted = (builder.validate(report) and screening['passed'] and anatomy['passed'] and reach_pass
                    and max(values['fit_residual_mm'] for values in solved.values()) < arm_design_tolerance_mm
                    and any(contact['seat'].values())
                    and all(any(contact['feet'][side].values()) for side in SIDE_NAMES))
        if accepted:
            return v, joints, q, t, {'passed':True,'contacts':contact,'geometry':report,
                'limb_sanity':anatomy,'targeted_self_clearance':screening,'arm_fit':solved,
                'arm_design_fit_tolerance_mm':arm_design_tolerance_mm,'applied_support_controls':applied_support,
                'wrist_forward_of_shoulder_mm':arm_forward, 'wrist_vertical_from_shoulder_mm':arm_vertical,
                'additional_arm_target_direction_mm':{'outward':outward_mm,'forward':forward_mm}}
        print(identifier, outward_mm, 'rejected', 'chair triangles',
              sum(report['intersecting_triangles_by_component'].values()), 'clearance',
              screening['minimum_vertex_surface_clearance_mm'], 'IK', {side:solved[side]['fit_residual_mm'] for side in SIDE_NAMES},
              'forward', arm_forward, 'support', builder.validate(report), 'anatomy', anatomy['passed'], flush=True)
    raise RuntimeError(f'{identifier} geometry did not meet the frozen support and pose rules')


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    model_dir = args.project/'model'
    neutral = model_dir/'seated_pose.npz'
    shape = model_dir/'smplx/SMPLX_NEUTRAL.npz'
    chair_path = model_dir/'chair.json'
    model = BodyModel(shape)
    reference, translation = load_pose(neutral)
    chair = json.loads(chair_path.read_text(encoding='utf-8'))
    builder = PilotBuilder(model, reference, translation, chair)
    old_ids, old_joints = existing_joints(args.project)
    args.output.mkdir(parents=True, exist_ok=True)
    if (args.output/'manifest.json').exists():
        raise FileExistsError('Use a new directory for generation after the completed reference manifest is written')
    cases = []
    for identifier, controls in CONTROLS.items():
        v, joints, pose, t, quality = fit_case(model, builder, reference, identifier, controls)
        difference = np.linalg.norm(joints[None, EVAL_JOINTS] - old_joints, axis=-1).mean(axis=-1) * 1000
        nearest = int(difference.argmin())
        assert float(difference[nearest]) > 3., 'New manually authored pose too near the historical corpus'
        quality.update({'pose_id':identifier, 'family':identifier.split('_')[0],
                        'control_intent':controls, 'source_sha256':{p.name:sha256(p.read_bytes()).hexdigest()
                                                                    for p in (neutral, shape, chair_path)},
                        'nearest_historical_pose':{'pose_id':old_ids[nearest],
                                                   'mean_13_joint_distance_mm':float(difference[nearest])}})
        dest = args.output/identifier
        if dest.exists():
            cached_q, cached_t = load_pose(dest/'pose.npz')
            with np.load(dest/'mesh.npz', allow_pickle=False) as cached:
                parity = (np.array_equal(cached['vertices'], v) and np.array_equal(cached['joints_m'], joints)
                          and np.array_equal(cached['faces'], model.faces))
            if not parity or not np.array_equal(cached_q, pose) or not np.array_equal(cached_t, t):
                raise ValueError(f'Refusing to replace verified geometry {dest}')
        else:
            dest.mkdir()
            save_pose(dest/'pose.npz', pose, t)
            np.savez_compressed(dest/'mesh.npz', vertices=v, faces=model.faces, joints_m=joints,
                                pose_native=pose, translation_native_m=t)
        write_json(dest/'quality.json', quality)
        cases.append({'pose_id':identifier,'family':quality['family'],'quality':f'{identifier}/quality.json',
                      'mesh':f'{identifier}/mesh.npz','pose':f'{identifier}/pose.npz'})
        print(identifier, 'PASS', quality['geometry']['seat_gap_mm'], quality['geometry']['feet_gap_mm'],
              'nearest', old_ids[nearest], round(float(difference[nearest]), 1), flush=True)
    write_json(args.output/'manifest.json', {'complete':True,'cases':cases})


if __name__ == '__main__':
    main()
