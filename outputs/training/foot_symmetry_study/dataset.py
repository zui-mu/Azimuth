"""Verified captures and inputs for the paired foot experiment."""
from collections import Counter
from itertools import combinations
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import torch

HERE = Path(__file__).resolve().parent
PAIRED = HERE.with_name('paired_foot_study')
sys.path.insert(0, str(PAIRED))
import data as preceding
from data import digest, feet, historical, read, tensors, write

STYLES = preceding.STYLES
CONFIG = {'pilot': (4, 4, 6), 'train': (16, 8, 6), 'val': (8, 8, 3), 'test': (24, 8, 3)}
SIDES = ('left', 'right')
preceding.HERE = HERE


def validate(split):
    count, poses, views = CONFIG[split]
    manifest = HERE / 'references' / f'{split}.json'
    rows = read(manifest)['examples']
    capture = read(HERE / 'captures' / f'{split}.json')
    assert digest(manifest) == capture['manifest'] and capture['projection_max_px'] < .01
    assert len(rows) == count * poses and len({row['id'] for row in rows}) == len(rows)
    assert Counter(Counter(row['family'] for row in rows).values()) == {poses: count}
    assets = {name: feet.geometry(HERE / 'furniture' / name) for name in capture['rigs']}
    expected = set()
    families = {}
    for row in rows:
        ref = preceding.reference(row)
        for name, value in row['reference_sha256'].items():
            assert digest(ref / name) == value, row['id']
        quality = read(ref / 'quality.json')
        geometry = quality['geometry']
        assert feet.previous.clear(geometry) and -.1 <= feet.previous.seat_gap(geometry) <= 5.
        observed = feet.previous.foot_heights(geometry).tolist()
        assert np.allclose(observed, [row['height_mm'][side] for side in SIDES], atol=.0001, rtol=0.)
        families.setdefault(row['family'], {})[row['action']] = row
        for look in STYLES:
            path = preceding.case_dir(row, look)
            records = read(path / 'cameras.json')
            assert records == capture['rigs'][row['furniture']] and len(records) == views
            assert read(path / 'registration.json')['furniture'] == row['furniture']
            for record in records:
                image = path / record['image']
                relative = image.relative_to(HERE).as_posix()
                assert digest(image) == capture['images'][relative]
                with Image.open(image) as picture:
                    assert picture.size == (512, 384)
                    picture.verify()
                expected.add(relative)
    assert expected == set(capture['images']) and len(expected) == count * poses * views * len(STYLES)
    height_difference, forward_difference = [], []
    for family in families.values():
        with np.load(preceding.reference(family['base']) / 'mesh.npz') as mesh:
            base = mesh['joints_m']
        for band in ('small',) if split == 'pilot' else ('small', 'medium', 'large'):
            shifts = []
            heights = []
            for side, ankle in zip(SIDES, (7, 8), strict=True):
                row = family[f'{band}_{side}']
                heights.append(row['height_mm'][side])
                with np.load(preceding.reference(row) / 'mesh.npz') as mesh:
                    shifts.append((mesh['joints_m'][ankle, 1] - base[ankle, 1]) * 1000.)
            height_difference.append(abs(heights[0] - heights[1]))
            forward_difference.append(abs(shifts[0] - shifts[1]))
    assert max(height_difference) <= .6 and max(forward_difference) <= 1.
    return rows, assets, dict(max_pair_height_difference_mm=float(max(height_difference)),
                              max_pair_ankle_advance_difference_mm=float(max(forward_difference)),
                              images=len(expected))


def triples(split):
    return ((0, 1, 2), (3, 4, 5)) if split in ('train', 'pilot') else ((0, 1, 2),)


@torch.no_grad()
def load_split(split, runtime, body, normal):
    rows, assets, receipt = validate(split)
    observations = []
    for row in rows:
        for appearance in STYLES:
            for group, item in enumerate(preceding.loaded_inputs(runtime, body, normal, row, appearance,
                                                  assets[row['furniture']], triples(split))):
                observations.append(dict(**item, viewing_group=group))
    return tensors(observations), receipt


def verify_separation():
    signatures = []
    for split in CONFIG:
        rows = read(HERE / 'references' / f'{split}.json')['examples']
        rigs = read(HERE / 'captures' / f'{split}.json')['rigs']
        signatures.append((set(rigs), {str((c['K'], c['R'], c['t'])) for group in rigs.values() for c in group},
                           {r['reference_sha256']['pose.npz'] for r in rows}, {r['family'] for r in rows}))
    for first, second in combinations(signatures, 2):
        assert all(a.isdisjoint(b) for a, b in zip(first, second, strict=True))
