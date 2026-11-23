"""Measure single-factor camera changes on fresh foot poses after validation selection."""
import argparse
from pathlib import Path
from shutil import copy2, copytree

import torch

from dataset import HERE, STYLES, digest, feet, preceding, read, write
from diagnose import previous_balanced, readings
from fit_head import RESULTS, load_checkpoint

CHECK = HERE / 'view_change'


def prepare():
    rows = [x for x in read(HERE/'references/test.json')['examples'] if x['action'] in
            ('base', 'reach', 'small_left', 'small_right')]
    assert len(rows) == 96
    for asset in {row['furniture'] for row in rows}:
        copytree(HERE/'furniture'/asset, CHECK/'furniture'/asset, dirs_exist_ok=True)
    for row in rows:
        source = preceding.reference(row)
        target = CHECK/'references/cases'/row['id']/'reference'
        target.mkdir(parents=True, exist_ok=True)
        for file in row['reference_sha256']:
            copy2(source/file, target/file)
    write(CHECK/'references/test.json', dict(examples=rows))
    print('prepared paired camera captures', len(rows), flush=True)


def validated_rigs(root):
    capture = read(root / 'captures/test.json')
    assert capture['manifest'] == digest(root / 'references/test.json')
    assert capture['projection_max_px'] < .01
    assert all(digest(root / file) == value for file, value in capture['images'].items())
    return capture['rigs']


def compare():
    choice = read(RESULTS/'selection.json')
    evidence = read(RESULTS/'blind.json')
    assert digest(RESULTS/'selection.json') == evidence['selection_sha256']
    rigs = [validated_rigs(root) for root in (HERE, CHECK)]
    for name in rigs[0]:
        records = [{str((x['K'], x['R'], x['t'])) for x in rig[name]} for rig in rigs]
        assert len(records[0]) == len(records[1]) == 3 and not (records[0] & records[1])
    runtime = feet.previous.Runtime()
    body, normal = feet.previous.load_model('conditioned')
    heads = {'current': feet.load_head('low'), 'previous_balanced': previous_balanced(),
             'selected': load_checkpoint(choice['selected'])}
    rows = read(CHECK/'references/test.json')['examples']
    assets = {name: feet.geometry(HERE/'furniture'/name) for name in rigs[0]}
    results = []
    for row in rows:
        for style in STYLES:
            states = {name: [] for name in heads}
            for root in (HERE, CHECK):
                preceding.HERE = root
                item, = preceding.loaded_inputs(runtime, body, normal, row, style, assets[row['furniture']], ((0,1,2),))
                for name, model in heads.items():
                    _, _, height = readings(model, item)
                    states[name].append((height > 8.).tolist())
            results.append(dict(id=row['id'], family=row['family'], action=row['action'], style=style,
                                states=states, expected=(item['target'] > 8.).tolist()))
    summary = {}
    for name in heads:
        summary[name] = {}
        for actions in ('all', 'ground', 'small_left', 'small_right'):
            options = [x for x in results if actions == 'all' or x['action'] == actions
                       or (actions == 'ground' and x['action'] in ('base', 'reach'))]
            pair = [x['states'][name] for x in options]
            flips = sum(a != b for a, b in pair)
            successful = sum(a == b == x['expected'] for (a, b), x in zip(pair, options, strict=True))
            summary[name][actions] = dict(total=len(pair), flips=flips, both_correct=successful)
    write(RESULTS/'camera_transfer.json', dict(summary=summary, cases=results))
    print(summary, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('prepare', 'compare'))
    phase = parser.parse_args().phase
    torch.set_num_threads(5)
    torch.set_num_interop_threads(1)
    dict(prepare=prepare, compare=compare)[phase]()
