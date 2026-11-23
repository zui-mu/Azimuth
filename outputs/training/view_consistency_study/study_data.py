"""Reuse established training data and validate doubly photographed fresh splits."""
from contextlib import contextmanager
from pathlib import Path
import sys

import torch

HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.with_name('foot_symmetry_study')
sys.path.insert(0, str(PREVIOUS))
import dataset as source
from dataset import digest, feet, historical, preceding, read, tensors, write
from fit_head import load_checkpoint as old_checkpoint

STYLES = source.STYLES
TRIPLES = ((0, 1, 2), (3, 4, 5))
CONFIG = {'view_val': (8, 8, 6), 'view_test': (16, 8, 6)}


@contextmanager
def using_fresh(split):
    original, underlying = source.HERE, preceding.HERE
    source.HERE = preceding.HERE = HERE
    source.CONFIG[split] = CONFIG[split]
    try:
        yield
    finally:
        source.HERE, preceding.HERE = original, underlying
        del source.CONFIG[split]


@torch.no_grad()
def load_fresh(split, runtime, body, normal):
    items = []
    with using_fresh(split):
        rows, assets, audit = source.validate(split)
        for row in rows:
            for look in STYLES:
                for view, sample in enumerate(preceding.loaded_inputs(
                    runtime, body, normal, row, look, assets[row['furniture']], TRIPLES
                )):
                    items.append(dict(**sample, viewing_group=view))
    return tensors(items), audit


def previous_head():
    return old_checkpoint(read(PREVIOUS/'results/selection.json')['selected'])


def pairs(items):
    groups = {}
    for i, sample in enumerate(items):
        key = sample['record']['id'], sample['appearance']
        groups.setdefault(key, {})[sample['viewing_group']] = i
    assert len(items) == len(groups) * 2 and all(set(group) == {0, 1} for group in groups.values())
    return [(group[0], group[1]) for group in groups.values()]


def fingerprints(root, split):
    rig = read(root/'captures'/f'{split}.json')['rigs']
    rows = read(root/'references'/f'{split}.json')['examples']
    return (set(rig), {str((c['K'], c['R'], c['t'])) for entries in rig.values() for c in entries},
            {row['reference_sha256']['pose.npz'] for row in rows}, {row['family'] for row in rows})
