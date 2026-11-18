"""Train an RGB-only shoulder, elbow and wrist locator on calibrated Azimuth images."""

import argparse
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

from azimuth.body import BodyModel, JOINT_INDEX
from azimuth.case import read_json
from azimuth.training.geometry_labels import joint_visibility
from azimuth.training.geometry_pose_net import project_joints
from azimuth.training.geometry_pilot import validate_roles
from azimuth.training.pose_net import unpack_pose
from azimuth.training.pose_train import EVAL_JOINTS, reconstruct_joints
from azimuth.training.train_views import CrossedViews, atomic_json, atomic_write, normalization

if __package__:
    from .upper_body_net import UpperBodyNet, decode_pixels
    from .upper_body_metrics import summarize
else:
    from upper_body_net import UpperBodyNet, decode_pixels
    from upper_body_metrics import summarize


PROJECT = Path(__file__).resolve().parents[3]
POINT_NAMES = ('left_shoulder', 'right_shoulder', 'left_elbow', 'right_elbow', 'left_wrist', 'right_wrist')
POINT_IDS = [JOINT_INDEX[name] for name in POINT_NAMES]
VIS_IDS = [EVAL_JOINTS.index(index) for index in POINT_IDS]
IMAGE_SIZE = (192, 144)
SEED = 2026
BATCH_SIZE = 12


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


class Capture:
    def __init__(self, data, pose_ids, cam_ids, body, chair):
        self.poses, self.ids = pose_ids, cam_ids
        q, t = zip(*(data.labels[pose] for pose in pose_ids))
        with torch.no_grad():
            all_joints = reconstruct_joints(body, torch.stack(q), torch.stack(t))
        self.joints = all_joints[:, POINT_IDS]
        self.cameras = torch.stack([data.cameras[name] for name in cam_ids])
        repeated_cameras = self.cameras.expand(len(pose_ids), -1, -1)
        self.pixels, depth = project_joints(self.joints, repeated_cameras)
        self.framed = (depth > 0) & ((self.pixels >= 0) & (self.pixels < 1)).all(-1)
        self.visible = joint_visibility(all_joints, repeated_cameras, chair)[..., VIS_IDS]
        self.images = torch.stack([data.image_tensor(pose, camera) for pose in pose_ids for camera in cam_ids])
        for pose in pose_ids:
            for camera in cam_ids:
                data.buffer.pop((pose, camera, IMAGE_SIZE), None)

    def batch(self, indices, device):
        images = self.images[indices].to(device, dtype=torch.float32).div_(127.5).sub_(1.)
        return (images, self.pixels.flatten(0, 1)[indices].to(device),
                self.visible.flatten(0, 1)[indices].to(device), self.framed.flatten(0, 1)[indices].to(device))


def loss_components(logits, visibility_logits, pixels, visible, framed):
    height, width = logits.shape[-2:]
    y, x = torch.meshgrid(torch.arange(height, device=logits.device) + .5,
                          torch.arange(width, device=logits.device) + .5, indexing='ij')
    targets = torch.where(framed[..., None], pixels, torch.zeros_like(pixels))
    sq = (x - targets[..., 0, None, None] * width).square() + (y - targets[..., 1, None, None] * height).square()
    target = (-sq / (2 * 1.5**2)).flatten(-2).softmax(-1)
    log_prediction = logits.flatten(-2).log_softmax(-1)
    kl = F.kl_div(log_prediction, target, reduction='none').sum(-1)
    # A labeled point behind a limb remains informative, but puts less pressure on the image branch.
    weight = torch.where(visible, 1., .15) * framed
    heatmap = (kl * weight).sum() / weight.sum().clamp_min(1.)
    visibility = F.binary_cross_entropy_with_logits(visibility_logits, visible.to(logits.dtype))
    return heatmap, visibility


def draws(example_count, steps):
    generator = torch.Generator().manual_seed(SEED + 1)
    groups = []
    while len(groups) < steps:
        permutation = torch.randperm(example_count, generator=generator)
        groups.extend(index for index in permutation.split(BATCH_SIZE) if index.numel() == BATCH_SIZE)
    return groups[:steps]


@torch.no_grad()
def infer_capture(network, capture, device):
    network.eval()
    points = []
    confidence = []
    for images in capture.images.split(BATCH_SIZE):
        images = images.to(device, dtype=torch.float32).div_(127.5).sub_(1.)
        logits, visibility = network(images)
        points.append(decode_pixels(logits).cpu())
        confidence.append(visibility.sigmoid().cpu())
    shape = (len(capture.poses), len(capture.ids), len(POINT_IDS))
    return torch.cat(points).reshape(*shape, 2), torch.cat(confidence).reshape(*shape)


def simple_pixel_error(points, capture):
    scale = torch.tensor(IMAGE_SIZE)
    distance = ((points - capture.pixels) * scale).norm(dim=-1)
    return float(distance[capture.visible].mean())


def train(args):
    torch.set_num_threads(args.threads)
    torch.manual_seed(SEED)
    device = torch.device(args.device)
    dataset = args.project / 'data/training/multiview_poses_v1'
    plan = read_json(args.plan)
    if (digest(dataset / 'manifest.json') != plan['dataset_manifest_sha256']
            or digest(dataset / 'cameras.json') != plan['cameras_sha256']):
        raise ValueError('Dataset or camera manifest differs from the existing study protocol')
    data = CrossedViews(args.project, dataset, IMAGE_SIZE)
    validate_roles(plan, data.pose_splits, data.camera_splits)
    bodies = args.project / 'model/smplx/SMPLX_NEUTRAL.npz'
    chairs = args.project / 'model/chair.json'
    body, chair = BodyModel(bodies), read_json(chairs)
    train_set = Capture(data, plan['train_pose_ids'], plan['training_camera_ids'], body, chair)
    validation_cameras = list(dict.fromkeys(cam for triple in plan['validation_triplets'] for cam in triple))
    validation = Capture(data, plan['validation_pose_ids'], validation_cameras, body, chair)
    indices = [[validation.ids.index(camera) for camera in triplet] for triplet in plan['validation_triplets']]
    stats, _ = normalization(data, train_set.poses, 'cpu')
    mean_q, mean_t = unpack_pose(stats['target_mean'], stats['fixed_pose'])
    with torch.no_grad():
        mean_joints = reconstruct_joints(body, mean_q[None], mean_t[None])[0, POINT_IDS]
    if (not train_set.visible.any() or not validation.visible.any() or
            not torch.isfinite(train_set.pixels).all() or not torch.isfinite(validation.pixels).all()):
        raise ValueError('Invalid landmark labels')
    source_hashes = {name: digest(Path(__file__).with_name(name)) for name in (
        'upper_body_study.py', 'upper_body_net.py', 'upper_body_metrics.py')}
    identity = {'plan_sha256': digest(args.plan), 'steps': args.steps, 'seed': SEED, 'threads': args.threads,
                'torch': str(torch.__version__), 'device': str(device), 'image_size': list(IMAGE_SIZE),
                'eval_every': args.interval, 'batch': BATCH_SIZE, 'source_sha256': source_hashes,
                'body_sha256': digest(bodies), 'chair_sha256': digest(chairs)}
    args.output.mkdir(parents=True, exist_ok=args.resume)
    model = UpperBodyNet().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.001)
    journal = args.output / 'training_state.pt'
    history, start, previous_time = [], 0, 0.
    if args.resume:
        saved = torch.load(journal, map_location=device, weights_only=True)
        if saved['identity'] != identity:
            raise ValueError('Checkpoint protocol differs from requested run')
        model.load_state_dict(saved['model_state'])
        optimizer.load_state_dict(saved['optimizer_state'])
        history, start, previous_time = saved['history'], saved['step'], saved['seconds']
    schedule = draws(len(train_set.images), args.steps)
    started = perf_counter()
    running = []

    def snapshot(step):
        points, _ = infer_capture(model, validation, device)
        value = simple_pixel_error(points, validation)
        elapsed = previous_time + perf_counter() - started
        losses = dict(zip(('heatmap', 'visibility'), np.mean(running, axis=0).tolist())) if running else {}
        history.append({'step': step, 'visible_pixel_error': value, 'loss': losses, 'seconds': elapsed})
        checkpoint = {'model_state': model.state_dict(), 'optimizer_state': optimizer.state_dict(),
                      'identity': identity, 'step': step, 'history': history, 'seconds': elapsed}
        atomic_write(journal, lambda stream: torch.save(checkpoint, stream))
        atomic_json(args.output / 'curve.json', history)
        print(f'Step {step}: held-out arm landmark pixel error {value:.3f}; losses {losses}', flush=True)
        running.clear()

    if not args.resume:
        print(f'{len(train_set.images)} training images; {len(validation.images)} held-out images', flush=True)
        snapshot(0)
    for step in range(start + 1, args.steps + 1):
        model.train()
        images, pixels, visible, framed = train_set.batch(schedule[step - 1], device)
        logits, visibility = model(images)
        heatmap, reliability = loss_components(logits, visibility, pixels, visible, framed)
        loss = heatmap + .2 * reliability
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if not torch.isfinite(loss) or any(parameter.grad is not None and not torch.isfinite(parameter.grad).all()
                                           for parameter in model.parameters()):
            raise ValueError(f'Nonfinite loss or gradient at step {step}')
        optimizer.step()
        running.append([float(heatmap.detach()), float(reliability.detach())])
        if step % args.interval == 0 or step == args.steps:
            snapshot(step)

    points, confidence = infer_capture(model, validation, device)
    summary = summarize(points, confidence, validation.pixels, validation.visible, validation.cameras,
                        validation.joints, mean_joints, indices, validation.poses, validation.ids,
                        image_size=IMAGE_SIZE, confidence_threshold=.5)
    atomic_json(args.output / 'evaluation.json', {'complete': True, 'steps': args.steps, 'identity': identity,
        'training_examples': len(train_set.images), 'validation_examples': len(validation.images),
        'training_points_weighted_visible': int(train_set.visible.sum()), **summary})
    camera_mean, _ = project_joints(mean_joints[None].expand(len(validation.poses), -1, -1),
                                    validation.cameras.expand(len(validation.poses), -1, -1))
    atomic_write(args.output / 'predictions.npz', lambda stream: np.savez_compressed(stream,
        pose_ids=np.array(validation.poses), camera_ids=np.array(validation.ids), joints_names=np.array(POINT_NAMES),
        predicted=points.numpy(), confidence=confidence.numpy(), reference=validation.pixels.numpy(),
        visible=validation.visible.numpy(), camera_mean=camera_mean.numpy(), camera_parameters=validation.cameras.numpy(),
        reference_joints_m=validation.joints.numpy(), mean_joints_m=mean_joints.numpy(), triple_indices=np.array(indices)))
    weights = {'model_state': {key: value.detach().cpu() for key, value in model.state_dict().items()},
               'image_size': list(IMAGE_SIZE), 'steps': args.steps, 'joint_names': list(POINT_NAMES)}
    atomic_write(args.output / 'weights.pt', lambda stream: torch.save(weights, stream))
    print(f'Completed {args.steps} steps, captured final evaluation and weights', flush=True)


@torch.no_grad()
def predict(args):
    torch.set_num_threads(args.threads)
    weights = torch.load(args.weights, map_location='cpu', weights_only=True)
    model = UpperBodyNet().eval()
    model.load_state_dict(weights['model_state'])
    with Image.open(args.image) as image:
        original = image.size
        resized = np.asarray(image.convert('RGB').resize(weights['image_size'], Image.Resampling.LANCZOS), dtype=np.float32)
    rgb = torch.from_numpy(resized.transpose(2, 0, 1)).unsqueeze(0).div_(127.5).sub_(1.)
    logits, visibility = model(rgb)
    points = decode_pixels(logits)[0]
    values = {name: {'normalized_xy': point.tolist(), 'original_pixel_xy': (point * torch.tensor(original)).tolist(),
                     'visibility_probability': conf.item()}
              for name, point, conf in zip(POINT_NAMES, points, visibility.sigmoid()[0])}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(args.output, {'image_size': list(original), 'points': values})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='mode', required=True)
    fit = commands.add_parser('train')
    fit.add_argument('--project', type=Path, default=PROJECT)
    fit.add_argument('--plan', type=Path, required=True)
    fit.add_argument('--output', type=Path, required=True)
    fit.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    fit.add_argument('--steps', type=int, default=1200)
    fit.add_argument('--interval', type=int, default=200)
    fit.add_argument('--threads', type=int, default=4)
    fit.add_argument('--resume', action='store_true')
    photo = commands.add_parser('predict')
    photo.add_argument('--image', type=Path, required=True)
    photo.add_argument('--weights', type=Path, required=True)
    photo.add_argument('--output', type=Path, required=True)
    photo.add_argument('--threads', type=int, default=4)
    args = parser.parse_args()
    if args.threads < 1 or (args.mode == 'train' and min(args.steps, args.interval) < 1):
        parser.error('Expected positive thread, step and interval counts')
    if args.mode == 'train':
        train(args)
    else:
        predict(args)


if __name__ == '__main__':
    main()
