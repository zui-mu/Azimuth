"""Build balanced, independent pose families for held-out appearance evaluation."""

import argparse
from pathlib import Path
import sys

import numpy as np
import torch

from azimuth.body import BodyModel, load_pose, save_pose
from azimuth.case import read_json, write_json
from azimuth.pilot_poses import PilotBuilder


PREVIOUS_STUDY = Path(__file__).resolve().parents[1] / 'lower_body_lift_study'
sys.path.insert(0, str(PREVIOUS_STUDY))
from build_lift_cases import STATES, build_family, sha256_file


SEED = 918601
HEIGHTS_MM = ((12., 44.), (49., 15.), (17., 53.), (36., 19.),
              (32., 27.), (22., 40.), (42., 25.), (55., 35.))


def specifications():
    rng = np.random.default_rng(SEED)
    sides = ('left', 'right')
    for index, heights in enumerate(HEIGHTS_MM, start=1):
        yield {
            'family': f'appearance_test_{index:02d}',
            'split': 'test',
            'support': (rng.uniform(2., 15.), rng.uniform(-6., 18.),
                        rng.uniform(-30., 40.), rng.uniform(-30., 40.), rng.uniform(.5, 3.5)),
            'head': (rng.uniform(-5., 7.), rng.uniform(-14., 14.)),
            'arms': {side: {
                'direction': [sign * rng.uniform(.125, .23), rng.uniform(.095, .228), rng.uniform(-.30, -.21)],
                'elbow_flex_deg': rng.uniform(40., 107.),
                'bend': [rng.uniform(-.35, .35), 1., rng.uniform(.17, .4)],
            } for side, sign in zip(sides, (-1, 1))},
            'heights_mm': dict(zip(sides, heights)),
            'ankle_forward_mm': {side: rng.uniform(14., 66.) for side in sides},
            'heel_to_forefoot_mm': {side: rng.uniform(-8., 13.) for side in sides},
        }


def generate(project, output):
    torch.set_num_threads(3)
    if output.exists():
        raise FileExistsError(f'Refusing to overwrite a reference set: {output}')

    model_path = project / 'model/smplx/SMPLX_NEUTRAL.npz'
    pose_path = project / 'model/seated_pose.npz'
    chair_path = project / 'model/chair.json'
    builder = PilotBuilder(BodyModel(model_path), *load_pose(pose_path), read_json(chair_path))
    rows = []
    for spec in specifications():
        family, applied = build_family(builder, spec)
        for state in STATES:
            (vertices, joints, pose, translation), quality = family[state]
            case_id = f"{spec['family']}_{state}"
            reference = output / 'cases' / case_id / 'reference'
            reference.mkdir(parents=True, exist_ok=False)
            save_pose(reference / 'pose.npz', pose, translation)
            np.savez_compressed(reference / 'mesh.npz', vertices=vertices, faces=builder.model.faces,
                                joints_m=joints, pose_native=pose, translation_native_m=translation)
            row = {'id': case_id, 'family': spec['family'], 'split': 'test', 'state': state,
                   'height_mm': quality['height_mm'], 'target_lift_mm': quality['target_lift_mm']}
            write_json(reference / 'quality.json', {**row, **quality, 'family_design': spec,
                                                    'applied_design': applied})
            row['reference_sha256'] = {name: sha256_file(reference / name)
                                       for name in ('pose.npz', 'mesh.npz', 'quality.json')}
            rows.append(row)
        print(spec['family'], {state: item[1]['height_mm'] for state, item in family.items()}, flush=True)

    sources = (model_path, pose_path, chair_path, Path(__file__), PREVIOUS_STUDY / 'build_lift_cases.py')
    write_json(output / 'examples.json', {
        'seed': SEED,
        'format_version': 1,
        'role': 'fresh held-out evaluation only',
        'sources_sha256': {path.name: sha256_file(path) for path in sources},
        'examples': rows,
    })


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    generate(args.project.resolve(), args.output.resolve())
