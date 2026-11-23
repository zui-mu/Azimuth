import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from azimuth.body import load_pose

stage = Path(__file__).resolve().parent
summary = json.loads((stage / 'summary.json').read_text())
project = Path('E:/Coding/personal/Azimuth')
manifest_path = Path(summary['dataset']) / 'manifest.json'
manifest = json.loads(manifest_path.read_text())
manifest_hash = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
evidence = {'checks': [], 'checkpoints': {}, 'issues': []}
def check(condition, label):
    if not condition:
        evidence['issues'].append(label)
    evidence['checks'].append({'check': label, 'passed': bool(condition)})
reports, evaluations = {}, {}
for run, meta in summary['runs'].items():
    directory = Path(meta['directory'])
    report = reports[run] = json.loads((directory / 'training.json').read_text())
    evaluation = evaluations[run] = json.loads((directory / 'evaluation.json').read_text())
    ids = report['training_pose_ids']
    allowed = manifest['pose_splits']['train']
    expected_ids = [p for p in allowed if manifest['pose_files'][p]['origin'] == 'pilot'] if run == 'baseline' else allowed
    check(ids == expected_ids == meta['training_pose_ids'], f'{run}: exact approved training subset')
    labels = [load_pose(project / manifest['pose_files'][p]['label']) for p in ids]
    poses = torch.from_numpy(np.stack([p for p, t in labels]))
    translations = torch.from_numpy(np.stack([t for p, t in labels]))
    targets = torch.cat([poses[:, :22].reshape(len(ids), 66), translations], dim=1)
    means = targets.mean(0)
    scales = targets.std(0, unbiased=False).maximum(torch.tensor([.025] * 66 + [.008] * 3))
    fixed = poses.mean(0)
    for key, value in summary['matched_protocol'].items():
        check(report[key] == value, f'{run}: matched protocol {key}')
    for mode in ('rgb', 'camera_only'):
        path = directory / mode / 'weights.pt'
        saved = torch.load(path, map_location='cpu', weights_only=True)
        curve = json.loads((directory / mode / 'curve.json').read_text())
        best = min(curve, key=lambda row: row['validation_joint_mm'])
        info = {'epoch': saved['epoch'], 'training_pose_count': len(ids), 'weights_sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
        for key, expected in [('target_mean', means), ('target_scale', scales), ('fixed_pose', fixed)]:
            info[key + '_max_absolute_difference'] = (saved[key] - expected).abs().max().item()
            check(torch.equal(saved[key], expected), f'{run}/{mode}: exact independently recomputed {key}')
        check(saved['training_pose_ids'] == ids, f'{run}/{mode}: checkpoint subset')
        check(saved['split'] == report['splits'] == manifest['pose_splits'], f'{run}/{mode}: checkpoint full split')
        check(saved['camera_splits'] == report['camera_splits'] == manifest['camera_splits'], f'{run}/{mode}: camera split')
        check(saved['image_size'] == report['image_size'], f'{run}/{mode}: image size')
        check(saved['dataset_manifest_sha256'] == manifest_hash, f'{run}/{mode}: dataset fingerprint')
        check(saved['camera_only'] == (mode == 'camera_only'), f'{run}/{mode}: camera-only flag')
        check(saved['epoch'] == best['step'] == report['training'][mode]['step'], f'{run}/{mode}: best validation checkpoint step')
        check(best['validation_joint_mm'] == report['training'][mode]['validation_joint_mm'], f'{run}/{mode}: best validation score')
        check(info['weights_sha256'] == meta['training'][mode]['weights_sha256'], f'{run}/{mode}: summary weights fingerprint')
        check(all(torch.isfinite(t).all() for t in saved['model_state'].values()), f'{run}/{mode}: finite model tensors')
        evidence['checkpoints'][run + '/' + mode] = info

metrics = ('joint_mpjpe_mm', 'pelvis_error_mm')
for group, row in summary['groups'].items():
    for run in ('baseline', 'expanded'):
        actual = evaluations[run][group]
        check(row['pose_count'] == actual['pose_count'] and row['triplets_per_pose'] == actual['triplets_per_pose'], f'{group}/{run}: group counts')
        for variant, scores in actual['variants'].items():
            for metric in metrics:
                check(row[run][variant][metric] == scores[metric], f'{group}/{run}/{variant}: summary {metric}')
                direct = sum(r[metric] for r in scores['by_triplet']) / len(scores['by_triplet'])
                check(abs(direct - scores[metric]) < 1e-10, f'{group}/{run}/{variant}: row average {metric}')
        for pose, values in row['by_pose'].items():
            check(values[run + '_used_for_training'] == (pose in reports[run]['training_pose_ids']), f'{group}/{run}/{pose}: training membership label')
            for variant, scores in actual['variants'].items():
                check(values[run][variant] == scores['by_pose'][pose], f'{group}/{run}/{pose}/{variant}: per-pose summary')
    for values in [row, *row['by_pose'].values()]:
        for variant in values['baseline']:
            for metric in metrics:
                delta = values['expanded'][variant][metric] - values['baseline'][variant][metric]
                check(values['expanded_minus_baseline'][variant][metric] == delta, f'{group}/{variant}/{metric}: difference sign/value')
        for run in ('baseline', 'expanded'):
            for control, gain in values['correct_rgb_gain_vs_control'][run].items():
                for metric in metrics:
                    expected = values[run][control][metric] - values[run]['rgb'][metric]
                    check(gain[metric] == expected, f'{group}/{run}/{control}/{metric}: correct-image gain sign/value')

evidence['check_count'] = len(evidence['checks'])
evidence['passed_count'] = sum(item['passed'] for item in evidence['checks'])
(stage / 'final_review_checks.json').write_text(json.dumps(evidence, indent=2) + '\n')
print(json.dumps({key: evidence[key] for key in ('check_count', 'passed_count', 'checkpoints', 'issues')}, indent=2))
