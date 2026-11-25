"""Frozen inference subset of infer.py."""

import numpy as np

def observation(points, scores, index, camera, cutoff):
    missing = dict(pixel=None, visibility=None, presence=None, valid=False, reason='no_person', model_index=index)
    if points is None:
        return missing
    x, y = [float(value) for value in points[index]]
    score = float(scores[index])
    if not np.isfinite([score, x, y]).all():
        return {**missing, 'reason': 'nonfinite'}
    reason = None
    if not (0 <= x < camera['width'] and 0 <= y < camera['height']):
        reason = 'outside_frame'
    elif score < cutoff:
        reason = 'below_native_keypoint_score'
    return dict(pixel=[x, y], visibility=float(np.clip(score, 0, 1)), presence=1.0, valid=reason is None, reason=reason, model_index=index, raw_score=score)
