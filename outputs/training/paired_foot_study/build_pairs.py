"""Generate paired seated poses with measured sole heights."""
import argparse
from collections import Counter
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[2]
sys.path.insert(0, str(HERE.with_name('multifurniture_study')))
import build_cases as prior
import furniture
from azimuth.body import load_pose, save_pose

ASSETS = {
    'train': {'bench': ((.413, .96, .42), (.450, 1.12, .445)),
              'bed': ((.428, 1.08, 1.62), (.456, 1.23, 1.77))},
    'val': {'bench': ((.425, 1.0, .425), (.441, 1.14, .452)),
            'bed': ((.438, 1.13, 1.66), (.452, 1.19, 1.74))},
    'test': {'bench': ((.417, 1.07, .435), (.453, 1.16, .465)),
             'bed': ((.432, 1.14, 1.65), (.462, 1.29, 1.82))},
}
FAMILIES_PER_ASSET = {'train': 8, 'val': 3, 'test': 6}
LIFT_BANDS = {'small': (8., 14.), 'medium': (14., 20.), 'large': (20., 65.)}
SIDES = ('left', 'right')


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def checked(builder, posed, side=None, band=None):
    ok, fitted, geometry = prior.source.quality(builder, *posed[2:])
    vertices, joints, pose, position = fitted
    heights = {s: min(gaps.values()) for s, gaps in geometry['feet_gap_mm'].items()}
    if not ok or any(not -.1 <= heights[s] <= 5. for s in SIDES if s != side):
        return None
    if side is not None:
        low, high = LIFT_BANDS[band]
        support = geometry['seat_gap_mm'][SIDES[1 - SIDES.index(side)]]
        if not (low < heights[side] <= high and support is not None and -.1 <= support <= 5.):
            return None
    if (not prior.sanity(builder.model, pose, position, vertices, joints, builder.pose)['passed']
            or not prior.clearance_screen(builder.model, vertices)['passed']
            or np.abs(np.rad2deg(pose[[4, 5], 0])).max() > 135.):
        return None
    return fitted, geometry, heights


def family(builder, mesh, rng, number):
    rejects = Counter()
    for trial in range(144):
        spec = prior.source.arms.base_spec(rng)
        ground, _ = prior.source.arms.build_ground(builder, spec, 0., .88)
        base = prior.settle(builder, mesh, *ground[2:])
        if base is None:
            rejects['base'] += 1
            continue
        poses = {'base': (base, None, 'ground')}
        side = SIDES[number % 2]
        for reach_trial in range(4):
            pose, shift = (x.copy() for x in base[0][2:])
            arm = SIDES[(number + reach_trial // 2) % 2]
            if reach_trial == 0:
                pose[3, 0] += np.deg2rad(rng.uniform(2., 7.))
                pose[9, 1] += np.deg2rad(rng.uniform(-5., 5.))
            options = prior.source.arms.options_for(rng, 'forward', arm)
            reach_fit = prior.fit_arm(builder.model, pose, shift, arm, *options)
            reach = checked(builder, (None, None, pose, shift))
            _, _, wrist = prior.source.arms.ARMS[arm]
            if (reach is not None and reach_fit['fit_residual_mm'] <= 3.
                    and reach[0][1][wrist, 1] - base[0][1][wrist, 1] >= .075):
                break
        else:
            rejects['reach'] += 1
            continue
        poses['reach'] = (reach, None, 'ground')
        for band, sides, target_range in (
            ('small', SIDES, (8.55, 13.75)),
            ('medium', SIDES, (14.3, 19.75)),
            ('large', (side,), (23., 53.)),
        ):
            for lifted in sides:
                height = rng.uniform(*target_range)
                for advance, sole_tilt in ((rng.uniform(-5., 12.), rng.uniform(-1.8, 2.2)), (0., 0.)):
                    lifted_pose, _ = prior.source.lift_leg(builder, base[0], lifted, height, advance, sole_tilt)
                    result = checked(builder, lifted_pose, lifted, band)
                    if result is not None and abs(result[2][lifted] - height) <= 1.:
                        break
                else:
                    rejects[f'{band}_{lifted}'] += 1
                    continue
                poses[f'{band}_{lifted}'] = (result, lifted, band)
        if len(poses) == 7:
            return poses, dict(rejects), trial + 1
    raise RuntimeError(f'{builder.chair["id"]} family {number}: {dict(rejects)}')


def asset_specs(split):
    for kind, sizes in ASSETS[split].items():
        for index, size in enumerate(sizes):
            yield f'{kind}_paired_{split}_{index + 1}', (split, kind, *size)


def build(split, smoke=False):
    furniture.HERE = HERE
    old = prior.source.arms.make_builder(PROJECT)
    neutral, location = load_pose(PROJECT / 'model/seated_pose.npz')
    examples = []
    sources = list(asset_specs(split))
    for ordinal, (name, spec) in enumerate(sources[:1] if smoke else sources):
        furniture.SIZES[name] = spec
        furniture.save_asset(name)
        asset = furniture.geometry(HERE / 'furniture' / name)
        builder = prior.PilotBuilder(old.model, neutral, location, asset)
        mesh = prior.MeshTraining(old.model, asset)
        split_seed = 271107 + list(ASSETS).index(split)
        for number in range(1 if smoke else FAMILIES_PER_ASSET[split]):
            family_id = f'{name}_{number + 1:02d}'
            receipt = HERE / 'references' / 'families' / f'{family_id}.json'
            if receipt.is_file():
                cached = furniture.read(receipt)['examples']
                if all(digest(HERE / 'references/cases' / row['id'] / 'reference' / file) == stamped
                       for row in cached for file, stamped in row['reference_sha256'].items()):
                    examples.extend(cached)
                    continue
                raise ValueError(f'Changed reference in {family_id}')
            rng = np.random.default_rng(np.random.SeedSequence([split_seed, ordinal, number]))
            cases, rejects, attempts = family(builder, mesh, rng, number + ordinal)
            rows = []
            for action, (result, side, band) in cases.items():
                (vertices, joints, pose, translation), check, heights = result
                case = f'{family_id}_{action}'
                folder = HERE / 'references/cases' / case / 'reference'
                folder.mkdir(parents=True, exist_ok=True)
                save_pose(folder / 'pose.npz', pose, translation)
                np.savez_compressed(folder / 'mesh.npz', vertices=vertices, joints_m=joints, faces=old.model.faces)
                row = dict(id=case, family=family_id, furniture=name, split=split,
                           band=band, action=action, lifted_side=side, height_mm=heights)
                furniture.write(folder / 'quality.json', dict(**row, geometry=check))
                row['reference_sha256'] = {key: digest(folder / key) for key in ('pose.npz', 'mesh.npz', 'quality.json')}
                rows.append(row)
            furniture.write(receipt, dict(examples=rows, rejects=rejects, attempts=attempts))
            examples.extend(rows)
            print(family_id, 'attempts', attempts, 'rejects', rejects, flush=True)
    furniture.write(HERE / 'references' / f'{"smoke" if smoke else split}.json', dict(examples=examples))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('split', choices=(*ASSETS, 'smoke'))
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    with torch.no_grad():
        build('train' if args.split == 'smoke' else args.split, smoke=args.split == 'smoke')
