"""Train and compare two RGB-to-SMPL-X models on a fixed camera protocol."""

import argparse
from hashlib import sha256
from pathlib import Path
from random import Random
import shutil
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from azimuth.body import BodyModel, save_pose
from azimuth.case import read_json
from azimuth.training.camera_curriculum import aggregate_responses, sample_camera_triplet, valid_triplet
from azimuth.training.image_diagnostic import evaluate_fixed
from azimuth.training.pose_data import load_example
from azimuth.training.pose_net import MultiViewPose, pack_pose, unpack_pose
from azimuth.training.pose_train import EVAL_JOINTS, reconstruct_joints
from azimuth.training.train_views import CrossedViews, atomic_json, atomic_write, normalization, save_estimate


PROJECT = Path(__file__).resolve().parents[3]
IMAGE_SIZE = (192, 144)
BATCH_SIZE = 6
SEED = 2026


def geometry_helpers():
    if __package__:
        from .geometry_pose_net import GeometryPose, project_joints
        from .geometry_labels import joint_visibility
    else:
        from geometry_pose_net import GeometryPose, project_joints
        from geometry_labels import joint_visibility
    return GeometryPose, project_joints, joint_visibility


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def validate_roles(plan, pose_splits, camera_splits):
    train = plan['train_pose_ids']
    val = plan['validation_pose_ids']
    pilots = plan['pilot_pose_ids']
    if (len(pilots) != BATCH_SIZE or len(set(pilots)) != BATCH_SIZE
            or not set(pilots) <= set(train) or len(set(train)) != len(train)
            or len(set(val)) != len(val) or len(val) < 2
            or set(train) != set(pose_splits['train'])
            or set(val) != set(pose_splits['validation']) or set(train) & set(val)):
        raise ValueError('Pilot poses must be drawn from the canonical training split')
    anchors = tuple(plan['pilot_fixed_triplet'])
    cameras = plan['training_camera_ids']
    val_triples = plan['validation_triplets']
    validation_cameras = {c for triple in val_triples for c in triple}
    if (len(cameras) < 3 or len(set(cameras)) != len(cameras)
            or not set(cameras).union(anchors) <= set(camera_splits['train'])
            or not val_triples or not validation_cameras <= set(camera_splits['validation'])
            or set(cameras).union(anchors) & validation_cameras):
        raise ValueError('Training and validation camera roles must match the dataset')
    angles = plan['camera_azimuth_deg']
    if not all(valid_triplet(t, angles) for t in [anchors, *val_triples]):
        raise ValueError('Expected three cameras with at least 25 degrees of azimuth separation')


def phase_plan(plan, phase):
    val_cameras = tuple(map(tuple, plan['validation_triplets']))
    if phase == 'fixed':
        poses = plan['pilot_pose_ids']
        return poses, {'fixed_camera': (poses, (tuple(plan['pilot_fixed_triplet']),)),
                       'known_pose_new_camera': (poses, val_cameras)}
    if phase == 'development':
        poses = plan['train_pose_ids']
        return poses, {'known_pose_new_camera': (plan['pilot_pose_ids'], val_cameras),
                       'heldout_pose_new_camera': (plan['validation_pose_ids'], val_cameras)}
    raise ValueError(f'Unknown training phase {phase}')


def training_schedule(plan, phase, steps, seed):
    poses, _ = phase_plan(plan, phase)
    if phase == 'fixed':
        return [tuple((pose, tuple(plan['pilot_fixed_triplet'])) for pose in poses)] * steps
    pose_rng, camera_rng = Random(seed), Random(seed + 1)
    schedule = []
    for _ in range(steps):
        triple = sample_camera_triplet(plan['training_camera_ids'], plan['camera_azimuth_deg'], camera_rng)
        schedule.append(tuple((pose, triple) for pose in pose_rng.sample(poses, BATCH_SIZE)))
    return schedule


class AuxiliaryTargets:
    def __init__(self, data, body, chair, project_joints, joint_visibility):
        self.data = data
        self.body = body
        self.chair = chair
        self.project = project_joints
        self.visibility = joint_visibility
        self.cache = {}

    @torch.no_grad()
    def batch(self, samples, device):
        for pose, triple in samples:
            missing = [camera for camera in triple if (pose, camera) not in self.cache]
            if missing:
                q, t = self.data.labels[pose]
                joints = reconstruct_joints(self.body, q[None].to(device), t[None].to(device))
                cameras = torch.stack([self.data.cameras[camera] for camera in missing])[None].to(device)
                pixels, _ = self.project(joints[:, EVAL_JOINTS], cameras)
                visible = self.visibility(joints, cameras, self.chair)
                for camera, xy, mask in zip(missing, pixels[0], visible[0]):
                    self.cache[pose, camera] = (xy.cpu(), mask.cpu())
        return tuple(torch.stack([torch.stack([self.cache[pose, camera][index] for camera in triple])
                                  for pose, triple in samples]).to(device) for index in (0, 1))


def auxiliary_losses(output, pixels, visible):
    logits = output['heatmap_logits']
    height, width = logits.shape[-2:]
    y, x = torch.meshgrid((torch.arange(height, device=logits.device) + .5) / height,
                          (torch.arange(width, device=logits.device) + .5) / width, indexing='ij')
    # Invisible/unframed joints supervise confidence only, and get no pixel target.
    pixels = torch.where(visible[..., None], pixels, torch.zeros_like(pixels))
    dx = (x - pixels[..., 0, None, None]) * width
    dy = (y - pixels[..., 1, None, None]) * height
    target = (-.5 * (dx.square() + dy.square()) / 1.25**2).flatten(-2).softmax(-1)
    divergence = F.kl_div(logits.flatten(-2).log_softmax(-1), target, reduction='none').sum(-1)
    count = visible.sum().clamp_min(1)
    map_loss = (divergence * visible).sum() / count
    xy_loss = F.smooth_l1_loss(output['pixels'] / .05, pixels / .05, reduction='none').mean(-1)
    point_loss = (xy_loss * visible).sum() / count
    confidence = F.binary_cross_entropy_with_logits(output['confidence_logits'], visible.to(logits.dtype))
    return map_loss, point_loss, confidence


def build_model(variant):
    if variant == 'baseline':
        return MultiViewPose()
    return geometry_helpers()[0]()


def parameters(raw, checkpoint):
    return unpack_pose(raw * checkpoint['target_scale'] + checkpoint['target_mean'], checkpoint['fixed_pose'])


@torch.no_grad()
def measure(model, data, body, checkpoint, evaluations, device, targets=None):
    model.eval()
    groups = {}
    for name, (poses, triples) in evaluations.items():
        rows = []
        for triple in triples:
            samples = [(pose, triple) for pose in poses]
            batch = data.batch(samples, device)
            row = evaluate_fixed(model, batch, checkpoint, body)
            # Preserve the error for the actual photo donor, not its previous batch index.
            row['camera_ids'] = list(triple)
            if targets is not None:
                images, cameras, q, t = batch
                _, aux = model(images, cameras, return_geometry=True)
                pixels, visible = targets.batch(samples, device)
                distance = (aux['pixels'] - pixels) * cameras.new_tensor(IMAGE_SIZE)
                visible_errors = distance.norm(dim=-1)[visible]
                evidence = aux['valid'] & (visible.sum(1) >= 2)
                gt_joints = reconstruct_joints(body, q, t)[:, EVAL_JOINTS]
                triangle_errors = ((aux['joints'] - gt_joints).norm(dim=-1) * 1000)[evidence]
                row['geometry'] = {'visible_pixel_count': int(visible.sum()),
                                   'mean_visible_error_px': visible_errors.mean().item() if visible_errors.numel() else None,
                                   'valid_triangulated_count': int(aux['valid'].sum()),
                                   'visible_triangulated_count': int(evidence.sum()),
                                   'mean_triangulated_error_mm': triangle_errors.mean().item() if triangle_errors.numel() else None}
            rows.append(row)
        groups[name] = {'aggregate': aggregate_responses(rows, poses), 'by_triplet': rows}
    return groups


def train(args):
    torch.set_num_threads(args.threads)
    torch.manual_seed(SEED)
    device = torch.device(args.device)
    dataset = args.project / 'data/training/multiview_poses_v1'
    data = CrossedViews(args.project, dataset, IMAGE_SIZE)
    plan = read_json(args.plan)
    if (digest(dataset / 'manifest.json') != plan['dataset_manifest_sha256']
            or digest(dataset / 'cameras.json') != plan['cameras_sha256']):
        raise ValueError('Dataset or calibration manifest changed after the protocol was frozen')
    validate_roles(plan, data.pose_splits, data.camera_splits)
    poses, evaluations = phase_plan(plan, args.phase)
    schedule = training_schedule(plan, args.phase, args.steps, SEED)
    body = BodyModel(args.project / 'model/smplx/SMPLX_NEUTRAL.npz').to(device)
    chair = read_json(args.project / 'model/chair.json')
    model = build_model(args.variant).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.001)
    stats, _ = normalization(data, poses, device)
    targets = None
    if args.variant == 'geometry':
        _, project_joints, visibility = geometry_helpers()
        targets = AuxiliaryTargets(data, body, chair, project_joints, visibility)
    identity = {'protocol_sha256': digest(args.plan), 'phase': args.phase, 'variant': args.variant,
                'steps': args.steps, 'seed': SEED, 'threads': args.threads, 'device': str(device),
                'torch': str(torch.__version__), 'evaluation_every_steps': args.interval,
                'files': {name: digest(Path(__file__).with_name(name)) for name in
                          ('geometry_pilot.py', 'geometry_pose_net.py', 'geometry_labels.py')},
                'body_sha256': digest(args.project / 'model/smplx/SMPLX_NEUTRAL.npz'),
                'chair_sha256': digest(args.project / 'model/chair.json')}
    folder = args.output / args.phase / args.variant
    folder.mkdir(parents=True, exist_ok=args.resume)
    journal = folder / 'training_state.pt'
    history = []
    previous_seconds = 0.
    start_step = 0
    if args.resume:
        saved = torch.load(journal, weights_only=True, map_location=device)
        if saved['identity'] != identity:
            raise ValueError('Run config changed since checkpoint')
        model.load_state_dict(saved['model_state'])
        optimizer.load_state_dict(saved['optimizer_state'])
        start_step, history = saved['step'], saved['history']
        previous_seconds = saved['seconds']
    started = perf_counter()

    def snapshot(step, losses, elapsed):
        scores = measure(model, data, body, stats, evaluations, device, targets)
        history.append({'step': step, 'losses': losses, 'scores': scores, 'seconds': elapsed})
        weights = {**{key: value.detach().cpu() for key, value in stats.items()},
                   'format_version': 1, 'epoch': step, 'architecture': args.variant,
                   'image_size': list(IMAGE_SIZE), 'camera_only': False,
                   'model_state': model.state_dict(), 'training_pose_ids': poses}
        atomic_write(journal, lambda stream: torch.save({**weights, 'identity': identity,
                     'optimizer_state': optimizer.state_dict(), 'step': step, 'history': history,
                     'seconds': elapsed}, stream))
        atomic_write(folder / 'weights.pt', lambda stream: torch.save(weights, stream))
        compact = {group: round(result['aggregate']['correct']['mean_13_joint_mm'], 3)
                   for group, result in scores.items()}
        atomic_json(folder / 'report.json', {'identity': identity, 'complete': step == args.steps,
                    'completed_steps': step, 'seconds': elapsed, 'history': history})
        print(args.phase, args.variant, step, compact, 'losses', losses, flush=True)

    if not args.resume:
        snapshot(0, {}, 0.)
    running = []
    for step in range(start_step + 1, args.steps + 1):
        samples = schedule[step - 1]
        images, cameras, q, t = data.batch(samples, device)
        model.train()
        extra = ()
        if targets is None:
            raw = model(images, cameras)
        else:
            raw, auxiliary = model(images, cameras, return_geometry=True)
            extra = auxiliary_losses(auxiliary, *targets.batch(samples, device))
        pq, pt = parameters(raw, stats)
        goal = (pack_pose(q, t) - stats['target_mean']) / stats['target_scale']
        true_joints = reconstruct_joints(body, q, t)[:, EVAL_JOINTS]
        points = reconstruct_joints(body, pq, pt)[:, EVAL_JOINTS]
        parameter_loss = F.smooth_l1_loss(raw, goal)
        joint_loss = F.smooth_l1_loss(points / .05, true_joints / .05)
        loss = parameter_loss + joint_loss
        if extra:
            loss = loss + extra[0] + .5 * extra[1] + .2 * extra[2]
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if not torch.isfinite(loss) or any(parameter.grad is not None and not torch.isfinite(parameter.grad).all()
                                           for parameter in model.parameters()):
            raise ValueError(f'Nonfinite loss or gradient in {args.phase}/{args.variant} step {step}')
        optimizer.step()
        running.append([float(value.detach()) for value in (loss, parameter_loss, joint_loss, *extra)])
        if step % args.interval == 0 or step == args.steps:
            keys = ('total', 'parameters', 'joints', 'heatmap', 'pixels', 'confidence')
            losses = dict(zip(keys, np.mean(running, axis=0).tolist()))
            snapshot(step, losses, previous_seconds + perf_counter() - started)
            running.clear()


def read_model(weights):
    checkpoint = torch.load(weights, map_location='cpu', weights_only=True)
    model = build_model(checkpoint['architecture']).eval()
    model.load_state_dict(checkpoint['model_state'])
    return model, checkpoint


@torch.no_grad()
def predict(args):
    torch.set_num_threads(args.threads)
    model, checkpoint = read_model(args.weights)
    inputs = load_example(args.case, image_size=tuple(checkpoint['image_size']))
    raw = model(inputs['images'][None], inputs['cameras'][None])
    q, t = parameters(raw, checkpoint)
    body = BodyModel(args.project / 'model/smplx/SMPLX_NEUTRAL.npz')
    vertices, joints = body(q[0], t[0])
    args.output.mkdir(parents=True, exist_ok=False)
    save_pose(args.output / 'pose.npz', q[0].numpy(), t[0].numpy())
    np.savez_compressed(args.output / 'mesh.npz', vertices=vertices.numpy(), faces=body.faces, joints_m=joints.numpy())


@torch.no_grad()
def demo(args):
    torch.set_num_threads(args.threads)
    plan = read_json(args.plan)
    demo = plan['demo']
    pose, triple = demo['pose_id'], demo['camera_ids']
    dataset = args.project / 'data/training/multiview_poses_v1'
    data = CrossedViews(args.project, dataset, IMAGE_SIZE)
    source = args.output / 'demo' / 'input'
    (source / 'images').mkdir(parents=True, exist_ok=False)
    for camera in triple:
        shutil.copy2(data.image_path(pose, camera), source / 'images' / f'{camera}.png')
    atomic_json(source / 'cameras.json', [data.records[camera] for camera in triple])
    body = BodyModel(args.project / 'model/smplx/SMPLX_NEUTRAL.npz')
    chair = read_json(args.project / 'model/chair.json')
    images, cameras, q, t = data.batch([(pose, triple)], 'cpu')
    vertices, joints = body(q[0], t[0])
    np.savez_compressed(args.output / 'demo' / 'reference.npz', vertices=vertices.numpy(), faces=body.faces,
                        joints_m=joints.numpy())
    results = {}
    for variant in ('baseline', 'geometry'):
        weights = args.output / 'development' / variant / 'weights.pt'
        model, checkpoint = read_model(weights)
        predicted = parameters(model(images, cameras), checkpoint)
        destination = args.output / 'demo' / variant
        destination.mkdir()
        results[variant] = save_estimate(destination, body, chair, predicted[0][0], predicted[1][0], q[0], t[0])
    atomic_json(args.output / 'demo' / 'metrics.json', {'pose_id': pose, 'camera_ids': triple, 'models': results})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='mode', required=True)
    for mode in ('train', 'predict', 'demo'):
        child = commands.add_parser(mode)
        child.add_argument('--project', type=Path, default=PROJECT)
        child.add_argument('--output', type=Path, required=True)
        child.add_argument('--threads', type=int, default=4)
        if mode != 'predict':
            child.add_argument('--plan', type=Path, required=True)
        if mode == 'train':
            child.add_argument('--phase', choices=('fixed', 'development'), required=True)
            child.add_argument('--variant', choices=('baseline', 'geometry'), required=True)
            child.add_argument('--steps', type=int, default=300)
            child.add_argument('--interval', type=int, default=50)
            child.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
            child.add_argument('--resume', action='store_true')
        if mode == 'predict':
            child.add_argument('--case', type=Path, required=True)
            child.add_argument('--weights', type=Path, required=True)
    args = parser.parse_args()
    if args.threads < 1 or (args.mode == 'train' and (args.steps < 1 or args.interval < 1)):
        parser.error('Threads, steps and interval must be positive')
    {'train': train, 'predict': predict, 'demo': demo}[args.mode](args)


if __name__ == '__main__':
    main()
