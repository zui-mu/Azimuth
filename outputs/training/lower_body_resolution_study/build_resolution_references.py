"""Build an independently seeded, fully held-out set of matched foot poses."""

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
from build_contact_references import (
    DISPLAY_JOINTS, SIDES, STATES, asset_paths, build_family, sha256_file,
)
from build_lift_cases import check_geometry


SEED = 295369
HEIGHTS_MM = (
    (6.9, 38.5), (22.1, 8.7), (11.6, 49.6), (53.8, 13.3),
    (14.8, 30.2), (33.7, 16.2), (19.6, 42.6), (26.8, 18.6),
)


def specifications():
    rng = np.random.default_rng(SEED)
    for index, heights in enumerate(HEIGHTS_MM, start=1):
        yield {
            'family': f'resolution_test_{index:02d}',
            'split': 'test',
            'support': (rng.uniform(2., 16.), rng.uniform(-6., 16.),
                        rng.uniform(-32., 38.), rng.uniform(-32., 38.), rng.uniform(.45, 3.6)),
            'head': (rng.uniform(-7., 8.), rng.uniform(-16., 16.)),
            'arms': {side: {
                'direction': [sign * rng.uniform(.125, .230), rng.uniform(.087, .240),
                              rng.uniform(-.301, -.208)],
                'elbow_flex_deg': rng.uniform(38., 106.),
                'bend': [rng.uniform(-.35, .35), 1., rng.uniform(.17, .42)],
            } for side, sign in zip(SIDES, (-1, 1))},
            'heights_mm': dict(zip(SIDES, heights)),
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
            case = output / 'cases' / name / 'reference'
            case.mkdir(parents=True, exist_ok=False)
            save_pose(case / 'pose.npz', pose, translation)
            np.savez_compressed(case / 'mesh.npz', vertices=vertices, faces=builder.model.faces,
                                joints_m=joints, pose_native=pose, translation_native_m=translation)
            row = {'id': name, 'family': spec['family'], 'split': 'test', 'state': state,
                   'height_mm': quality['height_mm'], 'target_lift_mm': quality['target_lift_mm']}
            write_json(case / 'quality.json', {**row, **quality, 'family_design': spec,
                                               'applied_design': applied})
            row['reference_sha256'] = {filename: sha256_file(case / filename)
                                       for filename in ('pose.npz', 'mesh.npz', 'quality.json')}
            examples.append(row)
        print(spec['family'], {state: quality['height_mm'] for state, (_, quality) in family.items()},
              flush=True)
    sources = (*asset_paths(project), Path(__file__), MATERIAL_STUDY / 'build_contact_references.py',
               STUDY.with_name('lower_body_lift_study') / 'build_lift_cases.py')
    write_json(output / 'examples.json', {
        'seed': SEED, 'format_version': 1, 'role': 'held-out native-resolution comparison',
        'sources_sha256': {path.name: sha256_file(path) for path in sources}, 'examples': examples,
    })


@torch.no_grad()
def audit(project, output):
    builder = make_builder(project)
    model = builder.model
    manifest = output / 'examples.json'
    rows = read_json(manifest)['examples']
    grouped = defaultdict(dict)
    hashes = 0
    for row in rows:
        case = output / 'cases' / row['id'] / 'reference'
        if row['split'] != 'test' or row['state'] in grouped[row['family']]:
            raise ValueError(f'Invalid held-out triplet member: {row["id"]}')
        for filename in ('pose.npz', 'mesh.npz', 'quality.json'):
            if sha256_file(case / filename) != row['reference_sha256'][filename]:
                raise ValueError(f'Hash mismatch: {case / filename}')
            hashes += 1
        pose, translation = load_pose(case / 'pose.npz')
        vertices, joints = model(torch.tensor(pose), torch.tensor(translation))
        vertices, joints = vertices.numpy(), joints.numpy()
        with np.load(case / 'mesh.npz') as mesh:
            np.testing.assert_allclose(vertices, mesh['vertices'], atol=1e-6, rtol=0)
            np.testing.assert_allclose(joints, mesh['joints_m'], atol=1e-6, rtol=0)
            np.testing.assert_array_equal(model.faces, mesh['faces'])
        grouped[row['family']][row['state']] = (row, (vertices, joints, pose, translation))
    if len(grouped) != len(HEIGHTS_MM) or len(rows) != len(HEIGHTS_MM) * len(STATES):
        raise ValueError('Unexpected number of held-out reference cases')

    lifts = {side: [] for side in SIDES}
    support, seats, bases = [], [], []
    for cases in grouped.values():
        if set(cases) != set(STATES):
            raise ValueError('A test family lacks a contact/lift state')
        _, anchor = cases['ground']
        bases.append(anchor[1][list(DISPLAY_JOINTS)])
        for row, fitted in cases.values():
            state = row['state']
            quality = check_geometry(builder, fitted, anchor, state, row['target_lift_mm'])
            if not quality['passed']:
                raise ValueError(f'Bad reference geometry: {row["id"]}, {quality["checks"]}')
            if any(abs(quality['height_mm'][side] - row['height_mm'][side]) > .001 for side in SIDES):
                raise ValueError(f'Manifest height disagrees with mesh: {row["id"]}')
            geom = quality['geometry']
            if state != 'ground':
                lifts[state].append(quality['height_mm'][state])
            seats.append(min(gap for gap in geom['seat_gap_mm'].values() if gap is not None))
            support.extend(gap for side, patch in geom['feet_gap_mm'].items()
                           if side != state for gap in patch.values())
    low = {side: sum(height < 20. for height in values) for side, values in lifts.items()}
    if any(count != 4 for count in low.values()):
        raise ValueError('Both feet must have four independent near-floor lifts')
    heights = [height for values in lifts.values() for height in values]
    report = {
        'manifest_sha256': sha256_file(manifest), 'families': len(grouped), 'poses': len(rows),
        'verified_reference_files': hashes, 'lift_range_mm': [min(heights), max(heights)],
        'low_lifts_by_side': low, 'support_range_mm': [min(support), max(support)],
        'furthest_seat_mm': max(seats),
        'minimum_upper_body_family_separation_mm': min(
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
