"""Evaluate the geometry residual in one trained pilot without updating weights."""

from pathlib import Path
import json

import torch

from azimuth.body import BodyModel
from azimuth.case import read_json
from azimuth.training.train_views import CrossedViews, atomic_json

from geometry_pilot import IMAGE_SIZE, measure, phase_plan, read_model


def weighted_geometry_metrics(triplets):
    rows = [row['geometry'] for row in triplets]
    scores = {'valid_triangulated_count': sum(row['valid_triangulated_count'] for row in rows)}
    for error_key, count_key in (
        ('mean_visible_error_px', 'visible_pixel_count'),
        ('mean_triangulated_error_mm', 'visible_triangulated_count'),
    ):
        count = sum(row[count_key] for row in rows)
        weighted_sum = sum(row[error_key] * row[count_key] for row in rows if row[count_key])
        scores[count_key] = count
        scores[error_key] = weighted_sum / count if count else None
    return scores


def main():
    torch.set_num_threads(4)
    stage = Path(__file__).resolve().parent
    project = Path('E:/Coding/personal/Azimuth')
    output = stage / 'results/development/geometry'
    data = CrossedViews(project, project / 'data/training/multiview_poses_v1', IMAGE_SIZE)
    body = BodyModel(project / 'model/smplx/SMPLX_NEUTRAL.npz')
    network, checkpoint = read_model(output / 'weights.pt')
    _, evaluation = phase_plan(read_json(stage / 'pilot_protocol.json'), 'development')
    report = read_json(output / 'report.json')
    if checkpoint['epoch'] != report['completed_steps'] or not report['complete']:
        raise ValueError('The checkpoint and training report must have the same final step')
    full = measure(network, data, body, checkpoint, evaluation, 'cpu')
    with network.geometry_residual.register_forward_hook(lambda _module, _inputs, value: torch.zeros_like(value)):
        ablated = measure(network, data, body, checkpoint, evaluation, 'cpu')

    summary = {'checkpoint_step': checkpoint['epoch'],
               'method': 'Zeros the geometry residual during inference on the same trained model',
               'groups': {}}
    for name in evaluation:
        full_group = full[name]['aggregate']
        off_group = ablated[name]['aggregate']
        reference_group = report['history'][-1]['scores'][name]['aggregate']
        for key in ('correct', 'swapped_vs_original', 'swapped_vs_donor', 'zero_image', 'training_mean_pose'):
            if abs(full_group[key]['mean_13_joint_mm'] - reference_group[key]['mean_13_joint_mm']) > .0001:
                raise ValueError(f'Final checkpoint scores differ from saved evaluation in {name}/{key}')
        summary['groups'][name] = {
            'full': full_group,
            'residual_disabled': off_group,
            'correct_delta_disabled_minus_full_mm': (
                off_group['correct']['mean_13_joint_mm'] - full_group['correct']['mean_13_joint_mm']),
            'spatial_metrics': {
                str(snapshot['step']): weighted_geometry_metrics(snapshot['scores'][name]['by_triplet'])
                for snapshot in (report['history'][0], report['history'][-1])},
        }
    atomic_json(stage / 'results/geometry_residual_audit.json', summary)
    print(json.dumps({name: {'full_mm': group['full']['correct']['mean_13_joint_mm'],
                             'off_mm': group['residual_disabled']['correct']['mean_13_joint_mm'],
                             'spatial_metrics': group['spatial_metrics']}
                      for name, group in summary['groups'].items()}, indent=2))


if __name__ == '__main__':
    main()
