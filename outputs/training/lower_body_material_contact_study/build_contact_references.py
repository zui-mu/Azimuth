"""Generate and audit matched SMPL-X contact and low-lift references."""

import argparse
from pathlib import Path
import sys

import numpy as np
import torch

from azimuth.body import BodyModel, load_pose, save_pose
from azimuth.case import read_json, write_json
from azimuth.collision import assess_mesh
from azimuth.pilot_poses import PilotBuilder


PREVIOUS_STUDY = Path(__file__).resolve().parents[1] / 'lower_body_lift_study'
sys.path.insert(0, str(PREVIOUS_STUDY))
from build_lift_cases import LEG_CHAIN, STATES, build_family, sha256_file


SEEDS = {'train': 764441, 'val': 620599, 'test': 882397}
HEIGHTS_MM = {
    'train': ((6.2, 43.), (30., 8.), (11., 24.), (55., 14.),
              (16., 34.), (42., 18.), (19., 50.), (23., 7.)),
    'val': ((9., 41.), (26., 16.5)),
    'test': ((6.5, 46.), (29., 7.2), (10.5, 31.), (51., 12.5),
             (14.5, 22.5), (36.5, 17.), (18.8, 53.5), (25.5, 19.)),
}
SIDES = ('left', 'right')
DISPLAY_JOINTS = (0, 3, 6, 9, 12, 15, 16, 17, 18, 19, 20, 21)


def specifications():
    for split, pairs in HEIGHTS_MM.items():
        rng = np.random.default_rng(SEEDS[split])
        for index, heights in enumerate(pairs, start=1):
            yield {
                'family': f'contact_{split}_{index:02d}',
                'split': split,
                'support': (rng.uniform(1., 15.), rng.uniform(-7., 18.),
                            rng.uniform(-34., 40.), rng.uniform(-34., 40.), rng.uniform(.35, 3.7)),
                'head': (rng.uniform(-6., 8.), rng.uniform(-15., 15.)),
                'arms': {side: {
                    'direction': [sign * rng.uniform(.122, .235), rng.uniform(.09, .232),
                                  rng.uniform(-.305, -.207)],
                    'elbow_flex_deg': rng.uniform(36., 108.),
                    'bend': [rng.uniform(-.37, .37), 1., rng.uniform(.16, .42)],
                } for side, sign in zip(SIDES, (-1, 1))},
                'heights_mm': dict(zip(SIDES, heights)),
                'ankle_forward_mm': {side: rng.uniform(-12., 47.) for side in SIDES},
                'heel_to_forefoot_mm': {side: rng.uniform(-5., 7.) for side in SIDES},
            }


def asset_paths(project):
    return (project / 'model/smplx/SMPLX_NEUTRAL.npz', project / 'model/seated_pose.npz',
            project / 'model/chair.json')


def generate(project, output):
    if output.exists():
        raise FileExistsError(f'Refusing to overwrite references: {output}')
    model_path, pose_path, chair_path = asset_paths(project)
    model = BodyModel(model_path)
    builder = PilotBuilder(model, *load_pose(pose_path), read_json(chair_path))
    rows = []
    for spec in specifications():
        family, applied = build_family(builder, spec)
        for state in STATES:
            (vertices, joints, pose, translation), quality = family[state]
            case_id = f"{spec['family']}_{state}"
            reference = output / 'cases' / case_id / 'reference'
            reference.mkdir(parents=True, exist_ok=False)
            save_pose(reference / 'pose.npz', pose, translation)
            np.savez_compressed(reference / 'mesh.npz', vertices=vertices, faces=model.faces,
                                joints_m=joints, pose_native=pose, translation_native_m=translation)
            row = {'id': case_id, 'family': spec['family'], 'split': spec['split'], 'state': state,
                   'height_mm': quality['height_mm'], 'target_lift_mm': quality['target_lift_mm']}
            write_json(reference / 'quality.json', {**row, **quality, 'family_design': spec,
                                                    'applied_design': applied})
            row['reference_sha256'] = {name: sha256_file(reference / name)
                                       for name in ('pose.npz', 'mesh.npz', 'quality.json')}
            rows.append(row)
        print(spec['family'], {state: item[1]['height_mm'] for state, item in family.items()}, flush=True)

    sources = (model_path, pose_path, chair_path, Path(__file__), PREVIOUS_STUDY / 'build_lift_cases.py')
    write_json(output / 'examples.json', {
        'seeds': SEEDS,
        'format_version': 1,
        'role': 'paired contact controls and unilateral foot lifts with family-level splits',
        'sources_sha256': {path.name: sha256_file(path) for path in sources},
        'examples': rows,
    })


@torch.no_grad()
def audit(project, output):
    model_path, _, chair_path = asset_paths(project)
    model = BodyModel(model_path)
    chair = read_json(chair_path)
    manifest = output / 'examples.json'
    rows = read_json(manifest)['examples']
    lookup, ground_joints = {}, {}
    gaps, support, seat_gaps = {}, [], []
    digests = set()
    for row in rows:
        case = output / 'cases' / row['id'] / 'reference'
        for name, digest in row['reference_sha256'].items():
            if sha256_file(case / name) != digest:
                raise ValueError(f'Reference hash mismatch: {case / name}')
            digests.add((row['id'], name))
        pose, translation = load_pose(case / 'pose.npz')
        vertices, joints = model(torch.tensor(pose), torch.tensor(translation))
        vertices, joints = vertices.numpy(), joints.numpy()
        with np.load(case / 'mesh.npz') as mesh:
            np.testing.assert_allclose(vertices, mesh['vertices'], atol=1e-6, rtol=0)
            np.testing.assert_allclose(joints, mesh['joints_m'], atol=1e-6, rtol=0)
            np.testing.assert_array_equal(model.faces, mesh['faces'])
        geometry = assess_mesh(vertices, model.faces, chair, model.template)
        if (geometry['ground_penetration_mm'] > .1 or geometry['maximum_sampled_penetration_mm'] > .1
                or any(geometry['intersecting_triangles_by_component'].values())
                or geometry['components_enclosed_by_human_mesh']):
            raise ValueError(f'Reference collision: {row["id"]}')
        seat = min(gap for gap in geometry['seat_gap_mm'].values() if gap is not None)
        if not -.1 <= seat <= 5.:
            raise ValueError(f'Missing reference seat contact: {row["id"]}')
        seat_gaps.append(seat)
        state = row['state']
        if state == 'ground':
            lookup[row['family']] = (pose, translation, joints, row['split'])
            ground_joints[row['family']] = joints[list(DISPLAY_JOINTS)]
        else:
            anchor_q, anchor_t, anchor_j, split = lookup[row['family']]
            if row['split'] != split:
                raise ValueError(f'Family straddles splits: {row["family"]}')
            fixed = [index for index in range(len(pose)) if index not in LEG_CHAIN[state]]
            np.testing.assert_array_equal(pose[fixed], anchor_q[fixed])
            np.testing.assert_array_equal(translation, anchor_t)
            np.testing.assert_allclose(joints[fixed], anchor_j[fixed], atol=1e-6, rtol=0)
            measured = min(geometry['feet_gap_mm'][state].values())
            if abs(measured - row['target_lift_mm']) > .5 or measured < 5.7:
                raise ValueError(f'Incorrect lifted-foot height: {row["id"]}')
            gaps.setdefault((split, state), []).append(measured)
        support.extend(gap for side, foot in geometry['feet_gap_mm'].items()
                       if side != state for gap in foot.values())
    if not all(-.1 <= gap <= 5. for gap in support):
        raise ValueError('A supporting foot lost contact')
    if len(rows) != 54 or len(digests) != 162 or len(ground_joints) != 18:
        raise ValueError('Incorrect size of the matched reference set')
    balance = {}
    for split, pairs in HEIGHTS_MM.items():
        balance[split] = {}
        for side in SIDES:
            heights = gaps[split, side]
            low = sum(value < 20. for value in heights)
            if len(heights) != len(pairs) or low != len(pairs) // 2:
                raise ValueError(f'Unbalanced low/high lifts: {split}/{side}')
            balance[split][side] = {'low': low, 'high': len(heights) - low}
    bases = list(ground_joints.values())
    separation = min(1000 * np.linalg.norm(a - b, axis=-1).mean()
                     for i, a in enumerate(bases) for b in bases[i + 1:])
    heights = [value for group in gaps.values() for value in group]
    report = {'manifest_sha256': sha256_file(manifest), 'families': len(ground_joints), 'poses': len(rows),
              'verified_reference_files': len(digests), 'lift_range_mm': [min(heights), max(heights)],
              'support_range_mm': [min(support), max(support)], 'furthest_seat_mm': max(seat_gaps),
              'minimum_upper_body_family_separation_mm': float(separation), 'lift_balance': balance}
    write_json(output / 'reference_audit.json', report)
    print(report, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--audit-only', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(3)
    function = audit if args.audit_only else generate
    function(args.project.resolve(), args.output.resolve())
