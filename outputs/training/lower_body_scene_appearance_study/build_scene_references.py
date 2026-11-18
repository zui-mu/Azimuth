"""Build matched fixed-chair foot lifts and one-arm reaches for scene contrasts."""

import argparse
from collections import defaultdict
from pathlib import Path
from shutil import copyfile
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
from build_contact_references import SIDES, STATES, asset_paths, build_family, sha256_file
from build_lift_cases import LEG_CHAIN, check_geometry


SEEDS = {'val': 934053, 'test': 975619}
HEIGHTS_MM = {
    'val': ((8.30, 34.60), (41.20, 16.40), (13.10, 51.80), (24.50, 7.20)),
    'test': ((7.80, 42.20), (35.40, 10.30), (12.10, 28.60), (51.30, 15.25),
             (17.60, 23.85), (43.70, 18.20), (19.10, 31.30), (26.40, 8.90)),
}
ACTIONS = (*STATES, 'reach')
WRISTS = (20, 21)


def fresh_families():
    for split, heights in HEIGHTS_MM.items():
        rng = np.random.default_rng(SEEDS[split])
        for index, pair in enumerate(heights, 1):
            yield {
                'family': f'scene_{split}_{index:02d}', 'split': split, 'index': index,
                'support': (rng.uniform(3., 16.), rng.uniform(-7., 16.),
                            rng.uniform(-30., 34.), rng.uniform(-32., 36.), rng.uniform(.50, 3.4)),
                'head': (rng.uniform(-7., 7.), rng.uniform(-14., 16.)),
                'arms': {side: {'direction': [sign * rng.uniform(.132, .217), rng.uniform(.080, .232),
                                             rng.uniform(-.292, -.206)],
                                'elbow_flex_deg': rng.uniform(43., 104.),
                                'bend': [rng.uniform(-.29, .32), 1., rng.uniform(.17, .40)]}
                         for side, sign in zip(SIDES, (-1, 1))},
                'heights_mm': dict(zip(SIDES, pair)),
                'ankle_forward_mm': {side: rng.uniform(-11., 42.) for side in SIDES},
                'heel_to_forefoot_mm': {side: rng.uniform(-4., 6.) for side in SIDES},
            }


def make_builder(project):
    model_file, pose_file, chair_file = asset_paths(project)
    return PilotBuilder(BodyModel(model_file), *load_pose(pose_file), read_json(chair_file))


def fit_reach(builder, ground, index):
    _, original_joints, original_pose, t = ground
    side = SIDES[(index - 1) % 2]
    sign = -1 if side == 'left' else 1
    selected = WRISTS[SIDES.index(side)]
    forward = ([.22, .26, -.11], 26.)
    outward = ([.29, .14, -.12], 23.)
    raised = ([.23, .21, .018], 49.)
    gestures = (forward, outward, raised)
    ordered = (*gestures[(index - 1) % 3:], *gestures[:(index - 1) % 3], ([.20, .275, -.095], 41.))
    for direction, flex in ordered:
        q = original_pose.copy()
        target = np.array(direction)
        target[0] *= sign
        fit = fit_arm(builder.model, q, t, side, target, flex, np.array([sign * .10, 1., .24]))
        vertices, joints = builder.forward(q, t)
        displacement = float(1000. * np.linalg.norm(joints[selected] - original_joints[selected]))
        fitted = vertices, joints, q, t
        quality = check_geometry(builder, fitted, fitted, 'ground', 0.)
        if quality['passed'] and fit['fit_residual_mm'] <= 3. and displacement >= 70.:
            return fitted, {**quality, 'reach_side': side, 'wrist_displacement_mm': displacement,
                            'reach_arm_fit': fit}
    raise ValueError(f'No supported arm reach for base {index} on the {side} side')


def write_manifest(path, examples, sources):
    staged = path.with_suffix('.tmp')
    write_json(staged, {'format_version': 1, 'role': 'matched scene appearance pose families',
                        'seeds': SEEDS, 'sources_sha256': sources, 'examples': examples})
    staged.replace(path)


def write_case(output, spec, action, fitted, quality, faces, source=None):
    vertices, joints, pose, translation = fitted
    name = f'{spec["family"]}_{action}'
    ref = output / 'cases' / name / 'reference'
    ref.mkdir(parents=True, exist_ok=False)
    if source is None:
        save_pose(ref / 'pose.npz', pose, translation)
        np.savez_compressed(ref / 'mesh.npz', vertices=vertices, faces=faces, joints_m=joints,
                            pose_native=pose, translation_native_m=translation)
    else:
        for file in ('pose.npz', 'mesh.npz'):
            copyfile(source / file, ref / file)
    row = {'id': name, 'family': spec['family'], 'split': spec['split'], 'action': action,
           'state': 'ground' if action == 'reach' else action, 'height_mm': quality['height_mm'],
           'target_lift_mm': quality['target_lift_mm']}
    if action == 'reach':
        row.update(reach_side=quality['reach_side'], wrist_displacement_mm=quality['wrist_displacement_mm'])
    write_json(ref / 'quality.json', {**row, **quality, 'family_design': spec})
    row['reference_sha256'] = {file: sha256_file(ref / file) for file in ('pose.npz', 'mesh.npz', 'quality.json')}
    return row


def read_train(base, row):
    source = base / 'cases' / row['id'] / 'reference'
    if any(sha256_file(source / file) != digest for file, digest in row['reference_sha256'].items()):
        raise ValueError(f'Original train control hash disagrees: {row["id"]}')
    q, t = load_pose(source / 'pose.npz')
    with np.load(source / 'mesh.npz') as mesh:
        fitted = mesh['vertices'], mesh['joints_m'], q, t
    return fitted, source


def generate(project, output):
    if output.exists():
        raise FileExistsError(f'Refusing to overwrite references: {output}')
    builder = make_builder(project)
    old = MATERIAL / 'references'
    train = defaultdict(dict)
    for row in read_json(old / 'examples.json')['examples']:
        if row['split'] == 'train':
            train[row['family']][row['state']] = row
    if len(train) != 8 or any(set(cases) != set(STATES) for cases in train.values()):
        raise ValueError('Expected eight complete source training controls')
    source_paths = (*asset_paths(project), Path(__file__), old / 'examples.json',
                    MATERIAL / 'build_contact_references.py',
                    STUDY.with_name('lower_body_lift_study') / 'build_lift_cases.py')
    sources = {source.name: sha256_file(source) for source in source_paths}
    examples = []
    for index, (family, cases) in enumerate(sorted(train.items()), 1):
        spec = {'family': f'scene_train_{index:02d}', 'split': 'train', 'source_family': family}
        ground, _ = read_train(old, cases['ground'])
        for state in STATES:
            original = cases[state]
            fitted, source = read_train(old, original)
            quality = check_geometry(builder, fitted, ground, state, original['target_lift_mm'])
            if not quality['passed']:
                raise ValueError(f'Original training geometry failed replay: {original["id"]}')
            examples.append(write_case(output, spec, state, fitted, quality, builder.model.faces, source))
        fitted, quality = fit_reach(builder, ground, index)
        examples.append(write_case(output, spec, 'reach', fitted, quality, builder.model.faces))
        print(spec['family'], 'reach mm', quality['wrist_displacement_mm'], flush=True)
    write_manifest(output / 'examples_train.json', examples, sources)
    for spec in fresh_families():
        family, design = build_family(builder, spec)
        for state, (fitted, quality) in family.items():
            examples.append(write_case(output, {**spec, 'applied_design': design}, state,
                                       fitted, quality, builder.model.faces))
        fitted, quality = fit_reach(builder, family['ground'][0], spec['index'])
        examples.append(write_case(output, spec, 'reach', fitted, quality, builder.model.faces))
        print(spec['family'], 'reach mm', quality['wrist_displacement_mm'], flush=True)
    write_manifest(output / 'examples.json', examples, sources)


@torch.no_grad()
def audit(project, output):
    builder = make_builder(project)
    model = builder.model
    manifest = output / 'examples.json'
    rows = read_json(manifest)['examples']
    if read_json(output / 'examples_train.json')['examples'] != [r for r in rows if r['split'] == 'train']:
        raise ValueError('Published training prefix differs from final study manifest')
    grouped = defaultdict(dict)
    hashes = 0
    for row in rows:
        ref = output / 'cases' / row['id'] / 'reference'
        if row['action'] in grouped[row['family']]:
            raise ValueError(f'Duplicate family action: {row["id"]}')
        if any(sha256_file(ref / file) != stamp for file, stamp in row['reference_sha256'].items()):
            raise ValueError(f'Changed reference: {row["id"]}')
        hashes += 3
        q, t = load_pose(ref / 'pose.npz')
        verts, joints = builder.forward(q, t)
        with np.load(ref / 'mesh.npz') as mesh:
            np.testing.assert_allclose(mesh['vertices'], verts, atol=1e-6, rtol=0)
            np.testing.assert_allclose(mesh['joints_m'], joints, atol=1e-6, rtol=0)
            np.testing.assert_array_equal(mesh['faces'], model.faces)
        grouped[row['family']][row['action']] = (row, (verts, joints, q, t))

    splits = {s: {'families': 0, 'poses': 0, 'low_lifts_by_side': dict.fromkeys(SIDES, 0),
                  'reach_by_side': dict.fromkeys(SIDES, 0)} for s in ('train', 'val', 'test')}
    lifts, reaches, foot_support, seat_support = [], [], [], []
    unaffected_joints = {side: [j for j in range(55) if j not in (*arm, *fingers)] for side, arm, fingers in
                         [('left', (16, 18, 20), range(25, 40)), ('right', (17, 19, 21), range(40, 55))]}
    for family in grouped.values():
        if set(family) != set(ACTIONS):
            raise ValueError('Incomplete four-action matched family')
        base_row, ground = family['ground']
        split = splits[base_row['split']]
        split['families'] += 1
        split['poses'] += len(family)
        for action, (row, fitted) in family.items():
            if row['split'] != base_row['split']:
                raise ValueError(f'Mixed family split: {row["id"]}')
            state = row['state']
            quality = check_geometry(builder, fitted, fitted if action == 'reach' else ground,
                                     state, row['target_lift_mm'])
            if not quality['passed'] or any(abs(row['height_mm'][s] - quality['height_mm'][s]) > .001 for s in SIDES):
                raise ValueError(f'Failed verified geometry: {row["id"]}, {quality["checks"]}')
            if action == 'reach':
                side = row['reach_side']
                fixed = unaffected_joints[side]
                np.testing.assert_array_equal(fitted[3], ground[3])
                np.testing.assert_array_equal(fitted[2][fixed], ground[2][fixed])
                np.testing.assert_allclose(fitted[1][fixed], ground[1][fixed], atol=1e-6, rtol=0)
                np.testing.assert_array_equal(fitted[2][list(LEG_CHAIN['left'] + LEG_CHAIN['right'])],
                                              ground[2][list(LEG_CHAIN['left'] + LEG_CHAIN['right'])])
                wrist = WRISTS[SIDES.index(side)]
                movement = float(1000. * np.linalg.norm(fitted[1][wrist] - ground[1][wrist]))
                if movement < 70. or abs(movement - row['wrist_displacement_mm']) > .001:
                    raise ValueError(f'Invalid wrist displacement: {row["id"]}')
                reaches.append(movement)
                split['reach_by_side'][side] += 1
            if state != 'ground':
                lift = row['height_mm'][state]
                lifts.append(lift)
                split['low_lifts_by_side'][state] += int(lift < 20.)
            report = quality['geometry']
            foot_support.extend(gap for side, patches in report['feet_gap_mm'].items()
                                if side != state for gap in patches.values())
            seat_support.append(min(gap for gap in report['seat_gap_mm'].values() if gap is not None))
    for role, count in (('train', 8), ('val', 4), ('test', 8)):
        info = splits[role]
        if (info['families'] != count or info['poses'] != count * 4 or
                any(v != count // 2 for v in (*info['low_lifts_by_side'].values(), *info['reach_by_side'].values()))):
            raise ValueError(f'Imbalanced pose controls: {role}')
    summary = {'manifest_sha256': sha256_file(manifest), 'verified_reference_files': hashes, 'splits': splits,
               'foot_lift_range_mm': [min(lifts), max(lifts)], 'wrist_displacement_range_mm': [min(reaches), max(reaches)],
               'supporting_sole_gap_range_mm': [min(foot_support), max(foot_support)],
               'largest_nearest_seat_gap_mm': max(seat_support)}
    write_json(output / 'reference_audit.json', summary)
    print(summary, flush=True)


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
