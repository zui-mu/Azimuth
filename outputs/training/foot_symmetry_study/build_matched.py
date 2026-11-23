"""Build left/right lift pairs with matched physical targets and independent families."""
import argparse
from collections import Counter
from pathlib import Path
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.with_name('paired_foot_study')))
import build_pairs as source

prior, furniture = source.prior, source.furniture
digest, SIDES = source.digest, source.SIDES
PROJECT = source.PROJECT

SPLITS = {
    'pilot': (2, {'bench': ((.424, 1.08, .442),), 'bed': ((.440, 1.18, 1.68),)}),
    'train': (4, {'bench': ((.414, .98, .431), (.439, 1.13, .451)),
                  'bed': ((.427, 1.07, 1.64), (.445, 1.20, 1.72))}),
    'val': (2, {'bench': ((.419, 1.02, .426), (.442, 1.18, .459)),
                'bed': ((.433, 1.15, 1.71), (.449, 1.23, 1.76))}),
    'test': (6, {'bench': ((.422, 1.01, .44), (.444, 1.17, .461)),
                 'bed': ((.430, 1.10, 1.67), (.447, 1.24, 1.80))}),
}
BANDS = {'small': (8.6, 13.6), 'medium': (14.4, 19.6), 'large': (23., 51.)}


def make_reach(builder, base, rng, ordinal):
    for try_number in range(4):
        pose, position = (x.copy() for x in base[0][2:])
        arm = SIDES[(ordinal + try_number // 2) % 2]
        options = prior.source.arms.options_for(rng, 'forward', arm)
        if try_number == 0:
            pose[3, 0] += np.deg2rad(rng.uniform(2., 6.))
        solved = prior.fit_arm(builder.model, pose, position, arm, *options)
        reach = source.checked(builder, (None, None, pose, position))
        _, _, wrist = prior.source.arms.ARMS[arm]
        if (reach is not None and solved['fit_residual_mm'] <= 3.
                and reach[0][1][wrist, 1] - base[0][1][wrist, 1] >= .075):
            return reach
    return None


def paired_lift(builder, base, rng, band, height):
    for advance, tilt in ((rng.uniform(-3., 8.), rng.uniform(-1.3, 1.5)), (0., 0.), (-4., .75)):
        results = {}
        for side in SIDES:
            candidate, _ = prior.source.lift_leg(builder, base[0], side, height, advance, tilt)
            result = source.checked(builder, candidate, side, band)
            if result is None or abs(result[2][side] - height) > .3:
                break
            joints = result[0][1]
            ankle = 7 if side == 'left' else 8
            if abs((joints[ankle, 1] - base[0][1][ankle, 1]) * 1000 - advance) > .5:
                break
            results[side] = (result, side, band)
        if len(results) == 2:
            return results
    return {}


def make_family(builder, mesh, rng, index, pilot):
    rejects = Counter()
    for attempt in range(144):
        spec = prior.source.arms.base_spec(rng)
        ground, _ = prior.source.arms.build_ground(builder, spec, 0., .88)
        base = prior.settle(builder, mesh, *ground[2:])
        if base is None:
            rejects['base'] += 1
            continue
        reach = make_reach(builder, base, rng, index)
        if reach is None:
            rejects['reach'] += 1
            continue
        cases = {'base': (base, None, 'ground'), 'reach': (reach, None, 'ground')}
        for band, bounds in BANDS.items():
            height = 11. if pilot else rng.uniform(*bounds)
            pair = paired_lift(builder, base, rng, band, height)
            if not pair:
                rejects[band] += 1
                break
            cases.update({f'{band}_{side}': result for side, result in pair.items()})
            if pilot:
                return cases, rejects, attempt + 1
        if len(cases) == 8:
            return cases, rejects, attempt + 1
    raise ValueError(f'{builder.chair["id"]} family {index} rejected: {dict(rejects)}')


def build(split):
    furniture.HERE = HERE
    model = prior.source.arms.make_builder(PROJECT).model
    neutral, translation = source.load_pose(PROJECT / 'model/seated_pose.npz')
    count, dimensions = SPLITS[split]
    rows = []
    for number, (kind, shapes) in enumerate(dimensions.items()):
        for ordinal, dimensions_for_asset in enumerate(shapes):
            asset_name = f'{kind}_matched_{split}_{ordinal + 1}'
            furniture.SIZES[asset_name] = (split, kind, *dimensions_for_asset)
            furniture.save_asset(asset_name)
            asset = furniture.geometry(HERE / 'furniture' / asset_name)
            builder = prior.PilotBuilder(model, neutral, translation, asset)
            mesh = prior.MeshTraining(model, asset)
            for sequence in range(count):
                family = f'{asset_name}_{sequence + 1:02d}'
                receipt = HERE / 'references/families' / f'{family}.json'
                if receipt.is_file():
                    previous = furniture.read(receipt)['examples']
                    assert all(digest(HERE/'references/cases'/row['id']/'reference'/name) == value
                               for row in previous for name, value in row['reference_sha256'].items())
                    rows.extend(previous)
                    continue
                rng = np.random.default_rng(np.random.SeedSequence([281773, list(SPLITS).index(split), number,
                                                                    ordinal, sequence]))
                poses, rejects, attempts = make_family(builder, mesh, rng, sequence + ordinal, split == 'pilot')
                group = []
                for action, ((fitted, checks, heights), side, band) in poses.items():
                    vertices, joints, q, t = fitted
                    case = f'{family}_{action}'
                    destination = HERE / 'references/cases' / case / 'reference'
                    destination.mkdir(parents=True, exist_ok=True)
                    source.save_pose(destination / 'pose.npz', q, t)
                    np.savez_compressed(destination / 'mesh.npz', vertices=vertices, faces=model.faces, joints_m=joints)
                    row = dict(id=case, family=family, furniture=asset_name, action=action, split=split, band=band,
                               lifted_side=side, height_mm=heights)
                    furniture.write(destination / 'quality.json', dict(**row, geometry=checks))
                    row['reference_sha256'] = {name: digest(destination / name)
                                               for name in ('pose.npz', 'mesh.npz', 'quality.json')}
                    group.append(row)
                furniture.write(receipt, dict(examples=group, attempts=attempts, rejects=dict(rejects)))
                rows.extend(group)
                print(family, attempts, dict(rejects), flush=True)
    furniture.write(HERE / 'references' / f'{split}.json', dict(examples=rows))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('splits', nargs='+', choices=tuple(SPLITS))
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    with torch.no_grad():
        for split in parser.parse_args().splits:
            build(split)
