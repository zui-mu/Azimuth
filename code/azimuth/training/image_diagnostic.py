"""Training-only diagnostics of RGB learning, with fixed-camera memorization."""
import argparse
import copy
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from azimuth.body import BodyModel, axis_angle_to_matrix
from azimuth.case import read_json
from azimuth.training.pose_net import MultiViewPose, pack_pose, unpack_pose
from azimuth.training.pose_train import EVAL_JOINTS, reconstruct_joints
from azimuth.training.train_views import CrossedViews, atomic_json, atomic_write, normalization, save_estimate


def validate_selection(selection, pose_splits, camera_splits):
    poses, cameras = selection['pose_ids'], selection['camera_ids']
    if (not 4 <= len(poses) <= 8 or len(set(poses)) != len(poses)
            or any(p not in pose_splits['train'] for p in poses)):
        raise ValueError('Diagnostic poses must be4–8 distinct TRAIN poses')
    if (len(cameras) != 3 or len(set(cameras)) != 3
            or any(c not in camera_splits['train'] for c in cameras)):
        raise ValueError('Diagnostic cameras must be3 distinct TRAIN cameras')


def choose_snapshot(weights, journal, which):
    for key in ('dataset_manifest_sha256', 'training_pose_ids'):
        if weights[key] != journal['config'][key]:
            raise ValueError(f'Checkpoint and journal disagree: {key}')
    if weights['epoch'] != journal['best_step']:
        raise ValueError('Selected checkpoint epoch differs from journal beststep')
    result = dict(weights)
    if which == 'last':
        result.update(epoch=journal['step'], model_state=journal['model_state'])
    elif which != 'best':
        raise ValueError('Snapshot must be best or last')
    return result


def validate_probe_source(config, training_pose_ids, dataset_sha256):
    if (config.get('dataset_manifest_sha256') != dataset_sha256
            or config.get('image_size') != [192, 144]
            or config.get('camera_only') is not False
            or sorted(config.get('training_pose_ids', [])) != sorted(training_pose_ids)):
        raise ValueError('Probe requires RGB192×144 weights trained on the entire declared training pool')


def score_points(predicted, targets):
    error = 1000 * torch.linalg.vector_norm(predicted - targets, dim=-1)
    return {'mean_13_joint_mm': error.mean().item(),
            'mean_12_limb_mm': error[:, 1:].mean().item(),
            'per_pose_13_joint_mm': error.mean(-1).tolist(),
            'worst_pose_13_joint_mm': error.mean(-1).max().item(),
            'per_joint_mm': error.mean(0).tolist()}


def image_response(correct, swapped, blank, targets, donors):
    if (targets.ndim != 3 or targets.shape[1:] != (13, 3)
            or any(value.shape != targets.shape or not torch.isfinite(value).all()
                   for value in (correct, swapped, blank, targets))):
        raise ValueError('Expected finite equal N×13×3 joint tensors')
    if sorted(donors) != list(range(len(targets))) or any(i == v for i, v in enumerate(donors)):
        raise ValueError('Donors must be a fixed-point-free permutation')
    distances = 1000 * torch.linalg.vector_norm(swapped[:, None] - targets[None, :], dim=-1).mean(-1)
    return {'correct': score_points(correct, targets),
            'swapped_vs_original': score_points(swapped, targets),
            'swapped_vs_donor': score_points(swapped, targets[donors]),
            'zero_image': score_points(blank, targets),
            'training_mean_joints': score_points(targets.mean(0, keepdim=True).expand_as(targets), targets),
            'swapped_nearest_pose_indices': distances.argmin(-1).tolist(),
            'donor_indices': list(donors),
            'image_swap_output_change_mm': (1000 * torch.linalg.vector_norm(correct - swapped, dim=-1).mean()).item(),
            'prediction_spread_mm': (1000 * torch.linalg.vector_norm(correct - correct.mean(0), dim=-1).mean()).item()}


def learning_gate(response, threshold_mm=5., wrong_image_gap_mm=20.):
    return bool(response['correct']['worst_pose_13_joint_mm'] <= threshold_mm
                and response['swapped_vs_donor']['worst_pose_13_joint_mm'] <= threshold_mm
                and response['swapped_nearest_pose_indices'] == response['donor_indices']
                and response['swapped_vs_original']['mean_13_joint_mm']
                    - response['correct']['mean_13_joint_mm'] >= wrong_image_gap_mm)


def decode(network, images, cameras, config, body):
    raw = network(images, cameras)
    q, t = unpack_pose(raw * config['target_scale'] + config['target_mean'], config['fixed_pose'])
    return raw, q, t, reconstruct_joints(body, q, t)[:, EVAL_JOINTS]


def objective(network, images, cameras, config, body, q, t):
    raw, _, _, predicted = decode(network, images, cameras, config, body)
    target = (pack_pose(q, t) - config['target_mean']) / config['target_scale']
    reference = reconstruct_joints(body, q, t)[:, EVAL_JOINTS]
    parameters = F.smooth_l1_loss(raw, target)
    joints = F.smooth_l1_loss(predicted / .05, reference / .05)
    return parameters + joints, parameters, joints


def evaluate_fixed(network, batch, config, body, camera_only=False):
    images, cameras, q, t = batch
    donors = list(range(1, len(q))) + [0]
    network.eval()
    with torch.no_grad():
        input_images = torch.zeros_like(images) if camera_only else images
        raw, pq, pt, points = decode(network, input_images, cameras, config, body)
        swapped = decode(network, input_images[donors], cameras, config, body)[3]
        blank = decode(network, torch.zeros_like(images), cameras, config, body)[3]
        reference = reconstruct_joints(body, q, t)[:, EVAL_JOINTS]
        report = image_response(points, swapped, blank, reference, donors)
        mean_q, mean_t = unpack_pose(config['target_mean'].expand(len(q), -1), config['fixed_pose'])
        report['training_mean_pose'] = score_points(reconstruct_joints(body, mean_q, mean_t)[:, EVAL_JOINTS], reference)
        target = (pack_pose(q, t) - config['target_mean']) / config['target_scale']
        report['standardized_parameter_rmse'] = torch.sqrt(torch.mean((raw - target).square())).item()
        rotations = axis_angle_to_matrix(pq[:, :22]) @ axis_angle_to_matrix(q[:, :22]).transpose(-1, -2)
        cosine = ((rotations.diagonal(dim1=-2, dim2=-1).sum(-1) - 1) / 2).clamp(-1, 1)
        degrees = torch.rad2deg(torch.acos(cosine))
        report['mean_rotation_error_deg'] = degrees.mean().item()
        report['worst_rotation_error_deg'] = degrees.max().item()
    report['passes_memorization_gate'] = learning_gate(report)
    return report


def vector_norm(tensors):
    items = [value.reshape(-1) for value in tensors if value is not None]
    return torch.linalg.vector_norm(torch.cat(items)).item() if items else 0.


def gradient_audit(network, batch, config, body):
    # Isolate the probe update from the inspected model and its persistent files.
    probe = copy.deepcopy(network).train()
    images, cameras, q, t = batch
    images = images.detach().clone().requires_grad_()
    before = {name: value.detach().clone() for name, value in probe.named_parameters()}
    optimizer = torch.optim.AdamW(probe.parameters(), lr=.001, weight_decay=.001)
    loss, lp, lj = objective(probe, images, cameras, config, body, q, t)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    if not torch.isfinite(loss) or any(p.grad is not None and not torch.isfinite(p.grad).all() for p in probe.parameters()):
        raise ValueError('Nonfinite loss or parameter gradient')
    gradients = {part: vector_norm(p.grad for name, p in probe.named_parameters() if name.startswith(part + '.'))
                 for part in ('encoder', 'view', 'regressor')}
    optimizer.step()
    updates = {part: vector_norm(p.detach() - before[name] for name, p in probe.named_parameters() if name.startswith(part + '.'))
               for part in gradients}
    with torch.no_grad():
        features = network.encoder(images.detach().flatten(0, 1)).reshape(len(q), 3, -1)
        per_view_features = features.std(0, unbiased=False).mean(-1).tolist()
        pixels = images.detach().std(0, unbiased=False).mean((1, 2, 3)).tolist()
    return {'loss_parameters': lp.item(), 'loss_joints': lj.item(), 'loss_total': loss.item(),
            'gradient_l2': gradients, 'one_probe_update_l2': updates,
            'input_gradient_l2': vector_norm([images.grad]),
            'mean_feature_std_across_poses_by_view': per_view_features,
            'mean_pixel_std_across_poses_by_view': pixels,
            'scope': 'one isolated copy update; historical weights untouched'}


def checkpoint_probe(args, data, body, selection, batch):
    paths = [args.source_run / 'rgb' / name for name in ('weights.pt', 'training_state.pt')]
    saved, journal = [torch.load(path, map_location='cpu', weights_only=True) for path in paths]
    validate_probe_source(saved, data.pose_splits['train'], data.manifest_sha256)
    report = {'source_files': {str(path): sha256(path.read_bytes()).hexdigest() for path in paths},
              'metric': '13joint includingpelvis; 12limb also reported', 'snapshots': {},
              'selection_sha256': sha256(args.selection.read_bytes()).hexdigest()}
    rng = Random(2031)
    triplets = [rng.sample(data.camera_splits['train'], 3) for _ in range(8)]
    report['broader_training_camera_triplets'] = triplets
    report['broader_training_pose_ids'] = data.pose_splits['train']
    for which in ('best', 'last'):
        config = choose_snapshot(saved, journal, which)
        network = MultiViewPose().eval()
        network.load_state_dict(config['model_state'])
        fixed = evaluate_fixed(network, batch, config, body)
        broader = []
        for triplet in triplets:
            sample = data.batch([(p, triplet) for p in data.pose_splits['train']], 'cpu')
            broader.append(evaluate_fixed(network, sample, config, body))
        report['snapshots'][which] = {'step': config['epoch'], 'fixed_samples': fixed,
                                     'gradient_audit': gradient_audit(network, batch, config, body),
                                     'broader_training_triplets': broader,
                                     'broader_mean_13_joint_mm': float(np.mean([row['correct']['mean_13_joint_mm'] for row in broader])),
                                     'broader_mean_swap_output_change_mm': float(np.mean([row['image_swap_output_change_mm'] for row in broader]))}
    atomic_json(args.output / 'checkpoint_probe.json', report)
    for name, row in report['snapshots'].items():
        print(name, row['step'], 'fixed', row['fixed_samples']['correct']['mean_13_joint_mm'],
              'broader', row['broader_mean_13_joint_mm'], 'swapchange', row['broader_mean_swap_output_change_mm'], flush=True)


def train_fixed(args, data, body, selection, batch):
    stats, _ = normalization(data, selection['pose_ids'], 'cpu')
    config = {'format_version': 1, **stats, 'split': data.pose_splits, 'camera_splits': data.camera_splits,
              'dataset_manifest_sha256': data.manifest_sha256, 'image_size': [192, 144],
              'training_pose_ids': selection['pose_ids'], 'training_camera_ids': selection['camera_ids'],
              'purpose': 'fixed TRAIN sample memorization diagnostic; not generalization validation'}
    protocol = {'selection_sha256': sha256(args.selection.read_bytes()).hexdigest(),
                'dataset_manifest_sha256': data.manifest_sha256, 'seed': 2026,
                'max_steps': 4000, 'eval_interval': 50, 'consecutive_passing_checks': 3,
                'optimizer': 'AdamW lr0.001 weight_decay0.001', 'augmentation': False,
                'scheduler': None, 'threads': 4, 'image_size': [192, 144],
                'metric': '13jointincludingpelvis', 'threshold_per_pose_mm': 5.,
                'minimum_wrong_image_gap_mm': 20., 'selection': selection}
    atomic_json(args.output / 'protocol.json', protocol)
    images, cameras, q, t = batch
    summary = {'runs': {}, 'purpose': config['purpose']}
    budget = 4000
    for name in ('rgb', 'camera_only'):
        folder = args.output / name
        folder.mkdir()
        camera_only = name == 'camera_only'
        torch.manual_seed(2026)
        network = MultiViewPose()
        optimizer = torch.optim.AdamW(network.parameters(), lr=.001, weight_decay=.001)
        input_images = torch.zeros_like(images) if camera_only else images
        initial_encoder = {key: value.detach().clone() for key, value in network.encoder.state_dict().items()}
        history, best, consecutive = [], None, 0
        initial = evaluate_fixed(network, batch, config, body, camera_only)
        atomic_json(folder / 'initial.json', initial)
        if not camera_only:
            atomic_json(folder / 'gradient_initial.json', gradient_audit(network, batch, config, body))
        start = perf_counter()
        for step in range(1, budget + 1):
            network.train()
            loss, parameters, joints = objective(network, input_images, cameras, config, body, q, t)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if not torch.isfinite(loss) or any(p.grad is not None and not torch.isfinite(p.grad).all() for p in network.parameters()):
                raise ValueError('Nonfinite loss/gradient during diagnostic')
            encoder_gradient = vector_norm(p.grad for p in network.encoder.parameters())
            optimizer.step()
            if step == 1 or step % 50 == 0 or step == budget:
                metrics = evaluate_fixed(network, batch, config, body, camera_only)
                worst = metrics['correct']['worst_pose_13_joint_mm']
                if best is None or worst < best['worst_pose_13_joint_mm']:
                    best = {'step': step, 'worst_pose_13_joint_mm': worst,
                            'model_state': copy.deepcopy(network.state_dict()), 'metrics': metrics}
                    weights = {**config, 'camera_only': camera_only, 'epoch': step, 'model_state': best['model_state']}
                    atomic_write(folder / 'weights.pt', lambda stream: torch.save(weights, stream))
                consecutive = consecutive + 1 if metrics['passes_memorization_gate'] else 0
                row = {'step': step, 'loss_parameters': parameters.item(), 'loss_joints': joints.item(),
                       'loss_total': loss.item(), 'mean_joint_mm': metrics['correct']['mean_13_joint_mm'],
                       'worst_pose_joint_mm': worst, 'encoder_gradient_l2': encoder_gradient,
                       'encoder_change_from_initial_l2': vector_norm(value - initial_encoder[key] for key, value in network.encoder.state_dict().items()),
                       'passes_gate': metrics['passes_memorization_gate'], 'seconds': perf_counter() - start}
                history.append(row)
                atomic_json(folder / 'curve.json', history)
                atomic_json(args.output / 'progress.json', {'run': name, **row, 'max_steps': budget})
                last = {**config, 'camera_only': camera_only, 'epoch': step, 'model_state': network.state_dict()}
                atomic_write(folder / 'last_weights.pt', lambda stream: torch.save(last, stream))
                print(name, step, 'mean', round(row['mean_joint_mm'], 3), 'worst', round(worst, 3),
                      'loss', round(loss.item(), 6), 'passes', row['passes_gate'], flush=True)
                if not camera_only and consecutive >= 3:
                    break
        if not camera_only:
            budget = step
        final_metrics = evaluate_fixed(network, batch, config, body, camera_only)
        atomic_json(folder / 'last_metrics.json', final_metrics)
        if not camera_only:
            atomic_json(folder / 'gradient_final.json', gradient_audit(network, batch, config, body))
        network.load_state_dict(best['model_state'])
        chosen = evaluate_fixed(network, batch, config, body, camera_only)
        atomic_json(folder / 'metrics.json', chosen)
        summary['runs'][name] = {'completed_steps': step, 'best_step': best['step'],
                                 'stopping_reason': 'three_consecutive_gate_passes' if consecutive >= 3 and not camera_only else 'fixed_budget',
                                 'selected_metrics': chosen, 'last_metrics': final_metrics}
        if not camera_only:
            chair = read_json(args.project / 'model/chair.json')
            with torch.no_grad():
                _, pq, pt, _ = decode(network, images, cameras, config, body)
                for i, pose in enumerate(selection['pose_ids']):
                    dest = args.output / 'predictions' / pose
                    mesh_metrics = save_estimate(dest, body, chair, pq[i], pt[i], q[i], t[i])
                    mesh_metrics.update(pose_id=pose, joint_mpjpe_13_mm=chosen['correct']['per_pose_13_joint_mm'][i])
                    atomic_json(dest / 'metrics.json', mesh_metrics)
        atomic_json(args.output / 'summary.json', summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=['probe', 'train'], required=True)
    for name in ('project', 'dataset', 'selection', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--source-run', type=Path)
    args = parser.parse_args()
    if args.mode == 'probe' and args.source_run is None:
        parser.error('--source-run required for probe')
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    data = CrossedViews(args.project, args.dataset, (192, 144))
    selection = read_json(args.selection)
    validate_selection(selection, data.pose_splits, data.camera_splits)
    args.output.mkdir(parents=True, exist_ok=False)
    body = BodyModel(args.project / 'model/smplx/SMPLX_NEUTRAL.npz')
    batch = data.batch([(pose, selection['camera_ids']) for pose in selection['pose_ids']], 'cpu')
    if not torch.equal(batch[1], batch[1][0:1].expand_as(batch[1])):
        raise ValueError('Camera feature tensors must be identical across poses')
    if args.mode == 'probe':
        checkpoint_probe(args, data, body, selection, batch)
    else:
        train_fixed(args, data, body, selection, batch)


if __name__ == '__main__':
    main()
