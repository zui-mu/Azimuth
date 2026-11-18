"""Build fixed-chair paired gestures with exact native SMPL-X arm labels."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
import sys

import numpy as np
import torch

from azimuth.body import BodyModel, load_pose, save_pose
from azimuth.case import read_json, write_json
from azimuth.expanded_poses import fit_arm
from azimuth.pilot_poses import PilotBuilder


STUDY = Path(__file__).resolve().parent
MATERIAL = STUDY.with_name('lower_body_material_contact_study')
sys.path.insert(0, str(MATERIAL))
from build_contact_references import asset_paths, sha256_file
from build_lift_cases import build_ground, check_geometry


COUNTS = {'train': 20, 'val': 4, 'test': 8}
SEEDS = {'train': 437391, 'val': 501627, 'test': 661019}
ACTIONS = ('base', 'forward', 'side', 'high', 'bend')
SIDES = ('left', 'right')
ARMS = {'left': (16, 18, 20), 'right': (17, 19, 21)}
MIN_REACH_MM = 85.


def make_builder(project):
    model_file, pose_file, chair_file = asset_paths(project)
    return PilotBuilder(BodyModel(model_file), *load_pose(pose_file), read_json(chair_file))


def base_spec(rng):
    return {'support': (rng.uniform(3., 15.), rng.uniform(-7.5, 15.),
                        rng.uniform(-32., 34.), rng.uniform(-34., 37.), rng.uniform(.65, 3.35)),
            'head': (rng.uniform(-7., 7.), rng.uniform(-15., 15.)),
            'arms': {side: {'direction': [sign * rng.uniform(.130, .214), rng.uniform(.078, .188),
                                         rng.uniform(-.290, -.224)],
                            'elbow_flex_deg': rng.uniform(39., 91.),
                            'bend': [rng.uniform(-.29, .32), 1., rng.uniform(.14, .37)]}
                     for side, sign in zip(SIDES, (-1., 1.))}}


def options_for(rng, action, side):
    """Sample spatial directions in chair axes, with action-specific range controls."""
    sign = -1. if side == 'left' else 1.
    if action == 'forward':
        direction = [sign * rng.uniform(.20, .42), rng.uniform(.78, 1.13), rng.uniform(-.48, -.08)]
        flex = rng.uniform(15., 42.)
        bend = [sign * rng.uniform(-.08, .28), .58, .72]
    elif action == 'side':
        direction = [sign * rng.uniform(.77, 1.12), rng.uniform(.19, .49), rng.uniform(-.58, -.15)]
        flex = rng.uniform(14., 47.)
        bend = [sign * .05, .83, .38]
    elif action == 'high':
        direction = [sign * rng.uniform(.38, .76), rng.uniform(.45, .88), rng.uniform(.44, .90)]
        flex = rng.uniform(16., 56.)
        bend = [sign * .29, .81, .38]
    else:
        direction = [sign * rng.uniform(.42, .75), rng.uniform(.35, .67), rng.uniform(-.91, -.55)]
        flex = rng.uniform(107., 127.)
        bend = [sign * rng.uniform(.12, .49), .85, rng.uniform(.36, .60)]
    return direction, flex, bend


def direction_check(action, side, shift, start_pose, end_pose):
    _, elbow, _ = ARMS[side]
    if action == 'forward':
        return shift[1] >= .075
    if action == 'side':
        return shift[0] * (-1. if side == 'left' else 1.) >= .075
    if action == 'high':
        return shift[2] >= .125
    return np.rad2deg(abs(end_pose[elbow, 1]) - abs(start_pose[elbow, 1])) >= 17.


def fit_reach(builder, base, side, action, rng):
    _, reference_joints, start, shift = base
    shoulder, elbow, wrist = ARMS[side]
    last = None
    for _ in range(12):
        pose = start.copy()
        params = options_for(rng, action, side)
        ik = fit_arm(builder.model, pose, shift, side, *params)
        # fit_arm also sets wrist orientation to its neutral mode. This study
        # only permits the shoulder and elbow local rotations to change.
        pose[wrist] = start[wrist]
        points, joints = builder.forward(pose, shift)
        move = joints[wrist] - reference_joints[wrist]
        amount = float(np.linalg.norm(move) * 1000.)
        if ik['fit_residual_mm'] > 3. or amount < MIN_REACH_MM:
            last = {'arm_fit_mm': ik['fit_residual_mm'], 'wrist_mm': amount}
            continue
        if not direction_check(action, side, move, start, pose):
            last = {'direction_check_failed': move.tolist()}
            continue
        fitted = points, joints, pose, shift
        quality = check_geometry(builder, fitted, fitted, 'ground', 0.)
        if not quality['passed']:
            last = {'checks': quality['checks'], 'wrist_mm': amount}
            continue
        same = [j for j in range(len(pose)) if j not in (shoulder, elbow)]
        np.testing.assert_array_equal(pose[same], start[same])
        return fitted, {**quality, 'reach_side': side, 'wrist_displacement_mm': amount,
                        'wrist_delta_m': move.tolist(), 'arm_target': ik, 'controls': params}
    raise ValueError(f'No supported {side} {action}: {last}')


def family(builder, rng, ordinal, role):
    for _ in range(6):
        controls = base_spec(rng)
        for extra, scale in ((0., 1.), (.030, 1.), (.061, .85), (.080, .65)):
            base, fitted_arms = build_ground(builder, controls, extra, scale)
            quality = check_geometry(builder, base, base, 'ground', 0.)
            if quality['passed'] and max(x['fit_residual_mm'] for x in fitted_arms.values()) <= 3.:
                break
        else:
            continue
        motion = {'base': (base, {**quality, 'base_controls': controls, 'base_arm_fit': fitted_arms})}
        try:
            for j, action in enumerate(ACTIONS[1:]):
                side = SIDES[(ordinal + j) % 2]
                motion[action] = fit_reach(builder, base, side, action, rng)
        except ValueError as failure:
            print(role, ordinal, 'retry family', failure, flush=True)
            continue
        return motion
    raise RuntimeError(f'Geometry failed for {role} family {ordinal}')


def write_case(output, role, group, action, fitted, quality, faces):
    vertices, joints, pose, translation = fitted
    name = f'{group}_{action}'
    ref = output / 'cases' / name / 'reference'
    ref.mkdir(parents=True, exist_ok=False)
    save_pose(ref / 'pose.npz', pose, translation)
    np.savez_compressed(ref / 'mesh.npz', vertices=vertices, faces=faces, joints_m=joints,
                        pose_native=pose, translation_native_m=translation)
    row = {'id': name, 'family': group, 'split': role, 'action': action, 'state': 'ground',
           'height_mm': quality['height_mm']}
    if action != 'base':
        row.update({key: quality[key] for key in ('reach_side', 'wrist_displacement_mm', 'wrist_delta_m')})
    write_json(ref / 'quality.json', {**row, **quality})
    row['reference_sha256'] = {key: sha256_file(ref / key) for key in ('pose.npz', 'mesh.npz', 'quality.json')}
    return row


def write_manifest(output, name, examples, sources):
    target = output / name
    temporary = target.with_suffix('.tmp')
    write_json(temporary, {'format_version': 1, 'purpose': 'direct two-arm local rotation supervision',
                           'seeds': SEEDS, 'sources_sha256': sources, 'examples': examples})
    temporary.replace(target)


@torch.no_grad()
def generate(project, output):
    if output.exists():
        raise FileExistsError(f'Refusing to replace existing references: {output}')
    builder = make_builder(project)
    inputs = (*asset_paths(project), Path(__file__),
              Path(__file__).resolve().parents[1] / 'lower_body_lift_study' / 'build_lift_cases.py',
              project / 'code/azimuth/expanded_poses.py')
    sources = {p.name: sha256_file(p) for p in inputs}
    examples = []
    for role, count in COUNTS.items():
        rng = np.random.default_rng(SEEDS[role])
        for n in range(count):
            name = f'arm_{role}_{n + 1:02d}'
            motion = family(builder, rng, n, role)
            for action, (fitted, quality) in motion.items():
                examples.append(write_case(output, role, name, action, fitted, quality, builder.model.faces))
            print(name, {k: round(v[1]['wrist_displacement_mm'], 1) for k, v in motion.items() if k != 'base'}, flush=True)
            if role == 'train' and n == 3:
                write_manifest(output, 'examples_pilot.json', examples, sources)
        if role == 'train':
            write_manifest(output, 'examples_train.json', examples, sources)
        if role == 'val':
            write_manifest(output, 'examples_dev.json', examples, sources)
    write_manifest(output, 'examples.json', examples, sources)


@torch.no_grad()
def audit(project, output):
    builder = make_builder(project)
    file = output / 'examples.json'
    rows = read_json(file)['examples']
    for name, expected in (('examples_pilot.json', rows[:20]), ('examples_train.json', rows[:100]),
                           ('examples_dev.json', rows[:120])):
        if read_json(output / name)['examples'] != expected:
            raise ValueError(f'Staged render manifest differs from final reference: {name}')
    groups = defaultdict(dict)
    motions = defaultdict(list)
    balance = defaultdict(Counter)
    floors, seats = [], []
    for row in rows:
        ref = output / 'cases' / row['id'] / 'reference'
        if not all(sha256_file(ref / key) == digest for key, digest in row['reference_sha256'].items()):
            raise ValueError(f'Reference file digest changed: {row["id"]}')
        pose, translation = load_pose(ref / 'pose.npz')
        vertices, joints = builder.forward(pose, translation)
        with np.load(ref / 'mesh.npz') as mesh:
            np.testing.assert_allclose(mesh['vertices'], vertices, atol=1e-6, rtol=0.)
            np.testing.assert_allclose(mesh['joints_m'], joints, atol=1e-6, rtol=0.)
            np.testing.assert_array_equal(mesh['faces'], builder.model.faces)
        fitted = vertices, joints, pose, translation
        quality = check_geometry(builder, fitted, fitted, 'ground', 0.)
        if not quality['passed'] or row['action'] in groups[row['family']]:
            raise ValueError(f'Invalid replay for {row["id"]}: {quality["checks"]}')
        floors.extend(f for side in SIDES for f in quality['geometry']['feet_gap_mm'][side].values())
        seats.append(min(x for x in quality['geometry']['seat_gap_mm'].values() if x is not None))
        groups[row['family']][row['action']] = (row, fitted)
    family_counts = Counter()
    for group in groups.values():
        if set(group) != set(ACTIONS):
            raise ValueError('Each group needs exactly all five gestures')
        baseline, base = group['base']
        role = baseline['split']
        family_counts[role] += 1
        for action in ACTIONS[1:]:
            row, current = group[action]
            side = row['reach_side']
            shoulder, elbow, wrist = ARMS[side]
            fixed_rotations = [i for i in range(55) if i not in (shoulder, elbow)]
            np.testing.assert_array_equal(base[2][fixed_rotations], current[2][fixed_rotations])
            np.testing.assert_array_equal(base[3], current[3])
            vector = current[1][wrist] - base[1][wrist]
            magnitude = float(np.linalg.norm(vector) * 1000.)
            if (row['split'] != role or magnitude < MIN_REACH_MM or abs(row['wrist_displacement_mm'] - magnitude) > .001
                    or not direction_check(action, side, vector, base[2], current[2])):
                raise ValueError(f'Invalid motion separation: {row["id"]}')
            motions[action].append(magnitude)
            balance[role][f'{action}_{side}'] += 1
    if dict(family_counts) != COUNTS:
        raise ValueError(f'Unexpected reference family counts: {family_counts}')
    for role, count in COUNTS.items():
        if any(balance[role][f'{motion}_{side}'] != count // 2 for motion in ACTIONS[1:] for side in SIDES):
            raise ValueError(f'Unbalanced active-arm assignments in {role}')
    stats = {'manifest_sha256': sha256_file(file), 'families_per_split': dict(family_counts), 'poses': len(rows),
             'verified_reference_files': 3 * len(rows), 'active_side_counts': {key: dict(value) for key, value in balance.items()},
             'wrist_displacement_range_mm': {key: [min(value), max(value)] for key, value in motions.items()},
             'sole_support_range_mm': [min(floors), max(floors)], 'largest_nearest_seat_gap_mm': max(seats)}
    write_json(output / 'reference_audit.json', stats)
    print(stats, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', type=Path, default=STUDY.parents[2])
    parser.add_argument('--output', type=Path, default=STUDY / 'references')
    parser.add_argument('--audit-only', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(3)
    if not args.audit_only:
        generate(args.project.resolve(), args.output.resolve())
    audit(args.project.resolve(), args.output.resolve())
