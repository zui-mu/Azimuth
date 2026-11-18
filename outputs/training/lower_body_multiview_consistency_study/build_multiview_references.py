"""Generate and audit independent pose groups for the multiview consistency study."""

import argparse
from collections import defaultdict
from itertools import combinations
from pathlib import Path
import sys

import numpy as np
import torch

from azimuth.body import BodyModel, load_pose, save_pose
from azimuth.case import read_json, write_json
from azimuth.pilot_poses import PilotBuilder


STUDY = Path(__file__).resolve().parent
MATERIAL_STUDY = STUDY.with_name('lower_body_material_contact_study')
sys.path.insert(0, str(MATERIAL_STUDY))
from build_contact_references import DISPLAY_JOINTS, SIDES, STATES, asset_paths, build_family, sha256_file
from build_lift_cases import check_geometry


SEEDS = {'val': 920647, 'test': 817229}
HEIGHTS_MM = {
    'val': ((7.55, 36.2), (42.8, 11.35), (16.85, 53.4), (27.3, 18.25)),
    'test': ((8.15, 45.4), (23.6, 9.45), (12.7, 37.65), (52.4, 13.85),
             (15.55, 32.8), (38.9, 16.45), (19.25, 47.1), (29.4, 19.65)),
}


def specifications():
    for split, pairs in HEIGHTS_MM.items():
        rng = np.random.default_rng(SEEDS[split])
        for index, heights in enumerate(pairs, start=1):
            yield {
                'family': f'multiview_{split}_{index:02d}',
                'split': split,
                'support': (rng.uniform(2., 16.), rng.uniform(-6., 16.),
                            rng.uniform(-32., 38.), rng.uniform(-32., 38.), rng.uniform(.45, 3.6)),
                'head': (rng.uniform(-7., 8.), rng.uniform(-16., 16.)),
                'arms': {side: {
                    'direction': [sign * rng.uniform(.125, .23), rng.uniform(.087, .24),
                                  rng.uniform(-.301, -.208)],
                    'elbow_flex_deg': rng.uniform(38., 106.),
                    'bend': [rng.uniform(-.35, .35), 1., rng.uniform(.17, .42)],
                } for side, sign in zip(SIDES, (-1, 1), strict=True)},
                'heights_mm': dict(zip(SIDES, heights, strict=True)),
                'ankle_forward_mm': {side: rng.uniform(-13., 44.) for side in SIDES},
                'heel_to_forefoot_mm': {side: rng.uniform(-5., 7.) for side in SIDES},
            }


def make_builder(project):
    model_path, seated_path, chair_path = asset_paths(project)
    return PilotBuilder(BodyModel(model_path), *load_pose(seated_path), read_json(chair_path))


def generate(project, output):
    if output.exists():
        raise FileExistsError(f'Refusing to overwrite references: {output}')
    builder = make_builder(project)
    examples = []
    for spec in specifications():
        family, applied = build_family(builder, spec)
        for state in STATES:
            (vertices, joints, pose, translation), quality = family[state]
            name = f'{spec["family"]}_{state}'
            reference = output / 'cases' / name / 'reference'
            reference.mkdir(parents=True, exist_ok=False)
            save_pose(reference / 'pose.npz', pose, translation)
            np.savez_compressed(reference / 'mesh.npz', vertices=vertices, faces=builder.model.faces,
                                joints_m=joints, pose_native=pose, translation_native_m=translation)
            row = {'id': name, 'family': spec['family'], 'split': spec['split'], 'state': state,
                   'height_mm': quality['height_mm'], 'target_lift_mm': quality['target_lift_mm']}
            write_json(reference / 'quality.json', {**row, **quality, 'family_design': spec,
                                                    'applied_design': applied})
            row['reference_sha256'] = {filename: sha256_file(reference / filename)
                                       for filename in ('pose.npz', 'mesh.npz', 'quality.json')}
            examples.append(row)
        print(spec['family'], {state: quality['height_mm'] for state, (_, quality) in family.items()},
              flush=True)
    sources = (*asset_paths(project), Path(__file__), MATERIAL_STUDY / 'build_contact_references.py',
               STUDY.with_name('lower_body_lift_study') / 'build_lift_cases.py')
    manifest = output / 'examples.json'
    temporary = manifest.with_suffix('.tmp')
    write_json(temporary, {'seeds': SEEDS, 'format_version': 1, 'role': 'validation and final held-out references',
                           'sources_sha256': {path.name: sha256_file(path) for path in sources},
                           'examples': examples})
    temporary.replace(manifest)


@torch.no_grad()
def audit(project, output):
    builder = make_builder(project)
    model = builder.model
    manifest = output / 'examples.json'
    rows = read_json(manifest)['examples']
    grouped = defaultdict(dict)
    hashes = 0
    for row in rows:
        if row['split'] not in HEIGHTS_MM or row['state'] in grouped[row['family']]:
            raise ValueError(f'Invalid reference group member: {row["id"]}')
        reference = output / 'cases' / row['id'] / 'reference'
        for filename in ('pose.npz', 'mesh.npz', 'quality.json'):
            if sha256_file(reference / filename) != row['reference_sha256'][filename]:
                raise ValueError(f'Hash mismatch: {reference / filename}')
            hashes += 1
        pose, translation = load_pose(reference / 'pose.npz')
        vertices, joints = model(torch.tensor(pose), torch.tensor(translation))
        vertices, joints = vertices.numpy(), joints.numpy()
        with np.load(reference / 'mesh.npz') as mesh:
            np.testing.assert_allclose(vertices, mesh['vertices'], atol=1e-6, rtol=0)
            np.testing.assert_allclose(joints, mesh['joints_m'], atol=1e-6, rtol=0)
            np.testing.assert_array_equal(model.faces, mesh['faces'])
        grouped[row['family']][row['state']] = (row, (vertices, joints, pose, translation))

    lifts = {split: {side: [] for side in SIDES} for split in HEIGHTS_MM}
    support, seats, bases = [], [], []
    for cases in grouped.values():
        if set(cases) != set(STATES):
            raise ValueError('A reference family lacks a ground, left or right state')
        ground, anchor = cases['ground']
        bases.append(anchor[1][list(DISPLAY_JOINTS)])
        for row, fitted in cases.values():
            state, split = row['state'], row['split']
            if split != ground['split']:
                raise ValueError(f'Grouped poses cross data splits: {row["id"]}')
            quality = check_geometry(builder, fitted, anchor, state, row['target_lift_mm'])
            if not quality['passed']:
                raise ValueError(f'Bad reference geometry: {row["id"]}, {quality["checks"]}')
            if any(abs(quality['height_mm'][side] - row['height_mm'][side]) > .001 for side in SIDES):
                raise ValueError(f'Manifest height disagrees with mesh: {row["id"]}')
            geometry = quality['geometry']
            if state != 'ground':
                lifts[split][state].append(quality['height_mm'][state])
            seats.append(min(gap for gap in geometry['seat_gap_mm'].values() if gap is not None))
            support.extend(gap for side, patch in geometry['feet_gap_mm'].items()
                           if side != state for gap in patch.values())

    splits = {}
    for split, sides in lifts.items():
        family_count = len(HEIGHTS_MM[split])
        if any(len(heights) != family_count or sum(h < 20. for h in heights) != family_count // 2
               or any(h <= 5. or h > 55. for h in heights) for heights in sides.values()):
            raise ValueError(f'Incorrect reference size or height balance for {split}')
        heights = [height for values in sides.values() for height in values]
        splits[split] = {'families': family_count, 'poses': family_count * len(STATES),
                         'lift_range_mm': [min(heights), max(heights)],
                         'low_lifts_by_side': {side: sum(h < 20. for h in values) for side, values in sides.items()}}
    if sum(info['poses'] for info in splits.values()) != len(rows):
        raise ValueError('Manifest reference count does not match the specified groups')
    report = {
        'manifest_sha256': sha256_file(manifest), 'families': len(grouped), 'poses': len(rows),
        'verified_reference_files': hashes, 'splits': splits, 'support_range_mm': [min(support), max(support)],
        'furthest_seat_mm': max(seats), 'minimum_upper_body_family_separation_mm': min(
            float(1000 * np.linalg.norm(a - b, axis=-1).mean()) for a, b in combinations(bases, 2)),
    }
    write_json(output / 'reference_audit.json', report)
    print(report, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', type=Path, default=STUDY.parents[2])
    parser.add_argument('--output', type=Path, default=STUDY / 'references')
    parser.add_argument('--audit-only', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(3)
    (audit if args.audit_only else generate)(args.project.resolve(), args.output.resolve())
