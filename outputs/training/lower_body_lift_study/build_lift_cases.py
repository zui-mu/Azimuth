"""Create matched three-state SMPL-X seated pose families for the lift study."""

import argparse
from hashlib import file_digest
from pathlib import Path

import numpy as np
import torch

from azimuth.body import BodyModel, load_pose, save_pose
from azimuth.case import read_json, write_json
from azimuth.collision import assess_mesh
from azimuth.expanded_poses import clearance_screen, fit_arm, sanity
from azimuth.pilot_poses import ANKLES, PilotBuilder


SEED = 6142026
LEFT = 'left'
RIGHT = 'right'
GROUND = 'ground'
STATES = (GROUND, LEFT, RIGHT)
LEG_CHAIN = {LEFT: (1, 4, 7, 10), RIGHT: (2, 5, 8, 11)}
DEVELOPMENT_SPLITS = ('train', 'train', 'val', 'train', 'test', 'train',
                      'train', 'val', 'train', 'train', 'test', 'train')
LIFT_HEIGHTS_MM = ((21., 34.), (32., 51.), (44., 24.), (54., 40.), (36., 52.), (26., 20.),
                   (41., 43.), (30., 47.), (52., 26.), (22., 37.), (49., 29.), (38., 55.))


def sha256_file(path):
    with path.open('rb') as source:
        return file_digest(source, 'sha256').hexdigest()


def family_specs():
    rng = np.random.default_rng(SEED)
    for index, (split, heights) in enumerate(zip(DEVELOPMENT_SPLITS, LIFT_HEIGHTS_MM), start=1):
        yield {
            'family': f'lift_family_{index:02d}',
            'split': split,
            'support': (rng.uniform(2., 15.), rng.uniform(-6., 18.),
                        rng.uniform(-30., 40.), rng.uniform(-30., 40.), rng.uniform(.5, 3.5)),
            'head': (rng.uniform(-5., 7.), rng.uniform(-14., 14.)),
            'arms': {side: {
                'direction': [sign * rng.uniform(.125, .23), rng.uniform(.095, .228), rng.uniform(-.30, -.21)],
                'elbow_flex_deg': rng.uniform(40., 107.),
                'bend': [rng.uniform(-.35, .35), 1., rng.uniform(.17, .4)],
            } for side, sign in ((LEFT, -1), (RIGHT, 1))},
            'heights_mm': dict(zip((LEFT, RIGHT), heights)),
            'ankle_forward_mm': {side: rng.uniform(14., 66.) for side in (LEFT, RIGHT)},
            'heel_to_forefoot_mm': {side: rng.uniform(-8., 13.) for side in (LEFT, RIGHT)},
        }


def build_ground(builder, spec, arm_adjustment, support_scale):
    _, _, pose, translation, _ = builder.build(*(v * support_scale for v in spec['support']), 0.)
    pitch, yaw = np.deg2rad(spec['head'])
    pose[15, 0] += pitch
    pose[12, 1] += .4 * yaw
    pose[15, 1] += .6 * yaw
    arm_fit = {}
    for side, sign in ((LEFT, -1), (RIGHT, 1)):
        arm = spec['arms'][side]
        direction = np.asarray(arm['direction'], dtype=float) + arm_adjustment * np.array([sign, .65, 0.])
        arm_fit[side] = fit_arm(builder.model, pose, translation, side, direction,
                                arm['elbow_flex_deg'], np.asarray(arm['bend'], dtype=float))

    # Pose blend shapes affect the full surface, so restore ground support after arm fitting.
    settled = PilotBuilder(builder.model, pose, translation, builder.chair)
    vertices, joints, pose, translation, _ = settled.build(0., 0., 0., 0., 0., 0.)
    return (vertices, joints, pose, translation), arm_fit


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


def check_geometry(builder, fitted, reference, state, target_height):
    vertices, joints, pose, translation = fitted
    model = builder.model
    geometry = assess_mesh(vertices, model.faces, builder.chair, model.template)
    arm_clearance = clearance_screen(model, vertices)
    anatomy = sanity(model, pose, translation, vertices, joints, builder.pose)
    knee_pitch_deg = np.rad2deg(pose[[4, 5], 0])
    feet = geometry['feet_gap_mm']
    heights = {side: min(foot.values()) for side, foot in feet.items()}
    excluded = LEG_CHAIN.get(state, ())
    unchanged = sorted(set(range(len(pose))) - set(excluded))
    checks = {
        'no_chair_intersection_above_0_1_mm': (
            not any(geometry['intersecting_triangles_by_component'].values())
            and not geometry['components_enclosed_by_human_mesh']
            and geometry['maximum_sampled_penetration_mm'] <= .1),
        'no_floor_penetration_above_0_1_mm': geometry['ground_penetration_mm'] <= .1,
        'seat_contact': any(gap is not None and -.1 <= gap <= 5. for gap in geometry['seat_gap_mm'].values()),
        'planted_support_feet': all(-.1 <= gap <= 5. for side, foot in feet.items()
                                   if side != state for gap in foot.values()),
        'target_foot_height': state == GROUND or abs(heights[state] - target_height) <= .5,
        'anatomy': anatomy['passed'],
        'knee_pitch_plausibility': bool(np.all(np.abs(knee_pitch_deg) <= 135.)),
        'arm_surface_clearance': arm_clearance['passed'],
        'matched_pose_and_root': bool(np.array_equal(reference[2][unchanged], pose[unchanged])
                                      and np.array_equal(reference[3], translation)),
        'matched_joint_positions': bool(np.max(np.abs(reference[1][unchanged] - joints[unchanged])) < 1e-6),
    }
    return {'passed': all(checks.values()), 'checks': checks, 'geometry': geometry,
            'anatomy': anatomy, 'knee_pitch_deg': knee_pitch_deg.tolist(), 'arm_clearance': arm_clearance,
            'height_mm': heights, 'target_lift_mm': target_height}


def build_family(builder, spec):
    for arm_adjustment, support_scale in ((0., 1.), (.032, 1.), (.064, .85), (.08, .65)):
        reference, arm_fit = build_ground(builder, spec, arm_adjustment, support_scale)
        quality = check_geometry(builder, reference, reference, GROUND, 0.)
        quality['arm_fit'] = arm_fit
        if not quality['passed'] or max(arm['fit_residual_mm'] for arm in arm_fit.values()) > 3.:
            print(spec['family'], 'retry ground', arm_adjustment, quality['checks'], flush=True)
            continue
        family = {GROUND: (reference, quality)}
        for side in (LEFT, RIGHT):
            target = spec['heights_mm'][side]
            for shift in (0., 22., -20., 46., -38.):
                forward = spec['ankle_forward_mm'][side] + shift
                fitted, residual = lift_leg(builder, reference, side, target, forward,
                                            spec['heel_to_forefoot_mm'][side])
                quality = check_geometry(builder, fitted, reference, side, target)
                if quality['passed'] and np.max(np.abs(residual)) < .5:
                    quality.update(ankle_forward_mm=forward, target_residual_mm=residual.tolist())
                    family[side] = fitted, quality
                    break
            else:
                print(spec['family'], 'retry lift', side, quality['checks'],
                      'seat gaps', quality['geometry']['seat_gap_mm'], 'residual', residual.tolist(), flush=True)
        if len(family) == len(STATES):
            return family, {'arm_adjustment_m': arm_adjustment, 'support_scale': support_scale}
    raise RuntimeError(f"{spec['family']} could not meet the geometry criteria for all three states")


def generate(project, output):
    torch.set_num_threads(3)
    model_dir = project / 'model'
    model_path = model_dir / 'smplx/SMPLX_NEUTRAL.npz'
    seated_path = model_dir / 'seated_pose.npz'
    chair_path = model_dir / 'chair.json'
    model = BodyModel(model_path)
    builder = PilotBuilder(model, *load_pose(seated_path), read_json(chair_path))
    manifest = output / 'examples.json'
    if manifest.exists():
        raise FileExistsError(f'Use a fresh directory. Existing manifest: {manifest}')
    examples = []
    for spec in family_specs():
        family, applied = build_family(builder, spec)
        for state in STATES:
            fitted, quality = family[state]
            vertices, joints, pose, translation = fitted
            case_id = f"{spec['family']}_{state}"
            reference = output / 'cases' / case_id / 'reference'
            reference.mkdir(parents=True, exist_ok=True)
            save_pose(reference / 'pose.npz', pose, translation)
            np.savez_compressed(reference / 'mesh.npz', vertices=vertices, faces=model.faces,
                                joints_m=joints, pose_native=pose, translation_native_m=translation)
            row = {'id': case_id, 'family': spec['family'], 'split': spec['split'], 'state': state,
                   'height_mm': quality['height_mm'], 'target_lift_mm': quality['target_lift_mm']}
            write_json(reference / 'quality.json', {**row, **quality, 'family_design': spec,
                                                    'applied_design': applied})
            row['reference_sha256'] = {name: sha256_file(reference / name)
                                       for name in ('pose.npz', 'mesh.npz', 'quality.json')}
            examples.append(row)
        print(spec['family'], spec['split'], {state: quality['height_mm']
                                             for state, (_, quality) in family.items()}, flush=True)
    write_json(manifest, {'seed': SEED, 'format_version': 1,
                          'sources_sha256': {path.name: sha256_file(path)
                                             for path in (model_path, seated_path, chair_path, Path(__file__))},
                          'examples': examples})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    generate(args.project, args.output)
