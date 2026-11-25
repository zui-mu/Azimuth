"""Frozen inference subset of build_cache.py."""

import numpy as np

POINT_NAMES = ('left_heel', 'left_forefoot', 'right_heel', 'right_forefoot', 'left_ankle', 'right_ankle', 'left_knee', 'right_knee', 'left_hip', 'right_hip', 'left_shoulder', 'right_shoulder', 'left_elbow', 'right_elbow', 'left_body_wrist', 'right_body_wrist', 'left_hand_wrist', 'right_hand_wrist', 'left_index_mcp', 'right_index_mcp', 'left_pinky_mcp', 'right_pinky_mcp')

POINT_INDICES = (19, 17, 22, 20, 15, 16, 13, 14, 11, 12, 5, 6, 7, 8, 9, 10, 91, 112, 96, 117, 108, 129)

def quality_of(point, views, name):
    if not point['valid']:
        return [0.0, 0.0, 0.0, 0.0]
    used = point['used_views']
    scores = [view['points'][name]['visibility'] for view in views if view['camera_id'] in used]
    selected = point['independently_held_out']
    if not selected:
        ratios = [result['error_px'] / point['reprojection_threshold_px'][key] for fold in point['candidates'] for key, result in fold.get('independently_held_out', {}).items() if result['error_px'] is not None]
    else:
        ratios = [result['error_px'] / point['reprojection_threshold_px'][key] for key, result in selected.items() if result['error_px'] is not None]
    return [1.0, float(np.mean(scores)), len(scores) / 3, float(np.median(ratios)) if ratios else 0.0]
