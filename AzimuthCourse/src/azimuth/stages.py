"""Independent course scoring adapter. No scoring targets on the prediction side."""
import json
from pathlib import Path

import numpy as np

from .export import _digest

FIELDS = ('pose', 'translation', 'joints', 'vertices')


def bind_stages(root, candidate, initial):
    changed = candidate['pre'][0] != candidate['post'][0]
    if changed:
        with (root / 'pre_selected.npz').open('xb') as f:
            np.savez_compressed(f, **{k: initial[k].numpy() for k in FIELDS})
    candidate.update(branch_changed=changed, stages={
        'pre_selected': 'pre_selected.npz' if changed else 'v1',
        'post_selected_before': 'v1', 'post_selected': 'refined',
    })
    if changed:
        candidate['pre_sha256'] = _digest(root / 'pre_selected.npz')


def load_stage(root, stage):
    root = Path(root)
    run = json.loads((root / 'run.json').read_bytes())
    c = run.get('candidate') or {}
    prefix = {'pre_selected': 'v1', 'post_selected_before': 'v1', 'post_selected': 'refined'}[stage]
    path = root / 'result.npz'
    if _digest(path) != run['outputs']['result.npz']['sha256']:
        raise ValueError('Result digest mismatch')
    if stage == 'pre_selected' and c.get('profile') == 'P3':
        if not c.get('pre') or not c.get('post'):
            raise ValueError('Independent pre-selection unavailable')
        if c['pre'][0] != c['post'][0]:
            path = root / 'pre_selected.npz'
            if not c.get('pre_sha256') or _digest(path) != c['pre_sha256']:
                raise ValueError('Independent pre-selection unavailable or corrupt')
            prefix = ''
    with np.load(root / 'result.npz') as base, np.load(path) as data:
        return dict(faces=base['faces'], **{
            k: data[(prefix + '_' if prefix else '') + k] for k in FIELDS})
