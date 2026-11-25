"""Frozen inference subset of collision.py."""

import numpy as np

SIDES = {'left': 1, 'right': -1}

def _template_array(template):
    if hasattr(template, 'detach'):
        template = template.detach().cpu().numpy()
    data = np.asarray(template)
    if data.ndim != 2 or data.shape[1] != 3:
        raise ValueError('Expected the native SMPL-X rest template with shape (V, 3)')
    return data

def _body_regions(template):
    x, y, z = _template_array(template).T
    posterior_pelvis_and_thigh = (y > -0.73) & (y < -0.38) & (z < -0.067)
    foot = y < -1.225
    return {side: {'seat': np.flatnonzero(posterior_pelvis_and_thigh & (x * sign > 0.02)), 'heel': np.flatnonzero(foot & (x * sign > 0.03) & (z < -0.024)), 'forefoot': np.flatnonzero(foot & (x * sign > 0.03) & (z >= -0.024))} for side, sign in SIDES.items()}
