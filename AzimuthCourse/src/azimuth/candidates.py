"""Explicit course research profiles. No discovery or implicit substitution."""
import hashlib
import json
from pathlib import Path
import torch
from .contracts import project_root
from .core.assets import course_root, asset_path
from .bundle import resolve_bundle

CHOICES = ('original', 'A', 'B', 'B1000', 'C200', 'D300', 'P3')


def resolve_candidate(name):
    if name not in CHOICES:
        raise ValueError('Unknown candidate')
    registry = course_root() / 'configs/course_candidates.json'
    cfg = json.loads(registry.read_bytes())
    if cfg['version'] != 1 or cfg['solver'] != 'obstacle_v5':
        raise ValueError('Unsupported registry')
    if name == 'original':
        for key, digest in cfg['packaged'].items():
            if hashlib.sha256(asset_path(key).read_bytes()).hexdigest() != digest:
                raise ValueError('Unexpected packaged model')
        return {}, None
    from .deployment import deployed, pin_profile, asset_mode
    pin_profile()
    local = asset_mode() == "standalone"
    root = project_root()
    def checked(path, digest):
        if local:
            return deployed(path)
        file = (root / path).resolve()
        if not file.is_relative_to(root) or hashlib.sha256(file.read_bytes()).hexdigest() != digest:
            raise ValueError('Invalid candidate identity')
        return file
    bundle = checked(cfg['bundle'], cfg['sha256'])
    if json.loads(bundle.read_bytes())['models'] != cfg['models']:
        raise ValueError('Bundle disagrees with registry')
    args = resolve_bundle(bundle, standalone=local)
    if name == 'A':
        return args, None
    item = cfg['profiles']['B' if name == 'P3' else name]
    file = checked(item['source'], item['sha256'])
    payload = torch.load(file, map_location='cpu', weights_only=True)
    if payload['schema'] != item['schema'] or payload['step'] != item['step']:
        raise ValueError('Incompatible Regression checkpoint')
    if name == 'P3':
        return args, file
    args['regression_checkpoint'] = file
    return args, None
