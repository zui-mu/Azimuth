"""Train calibrated SMPL-X pose fusion and controlled mesh/contact variants."""
import argparse
import copy
from hashlib import sha256
from pathlib import Path
from random import Random
import shutil
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from azimuth.body import BodyModel, JOINT_INDEX, save_pose
from azimuth.case import read_json
from azimuth.training.camera_curriculum import aggregate_responses, sample_camera_triplet
from azimuth.training.geometry_pilot import validate_roles
from azimuth.training.image_diagnostic import image_response, score_points
from azimuth.training.pose_data import load_example
from azimuth.training.pose_net import pack_pose, unpack_pose
from azimuth.training.pose_train import EVAL_JOINTS, reconstruct_joints
from azimuth.training.train_views import CrossedViews, atomic_json, atomic_write, normalization, save_estimate
from azimuth.training.upper_body_net import UpperBodyNet

if __package__:
    from .arm_pose_fusion import ArmPoseFusion, ARM_JOINT_NAMES, infer_landmarks
    from .mesh_training import MeshTraining
    from .phase45_eval import mesh_metrics
else:
    from arm_pose_fusion import ArmPoseFusion, ARM_JOINT_NAMES, infer_landmarks
    from mesh_training import MeshTraining
    from phase45_eval import mesh_metrics


PROJECT = Path(__file__).resolve().parents[3]
IMAGE_SIZE = (192, 144)
SEED = 2026
CONTACT_TERMS = {'chair_penetration': .12, 'floor_penetration': .12,
                 'seat_contact': .06, 'sole_contact': .06}
VARIANTS = {'pose_only': {}, 'mesh': {'mesh': .25},
            'mesh_contact': {'mesh': .25, **CONTACT_TERMS}}


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def write_checkpoint(path, value):
    atomic_write(path, lambda stream: torch.save(value, stream))


def load_locator(path, device):
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    if checkpoint['joint_names'] != list(ARM_JOINT_NAMES) or tuple(checkpoint['image_size']) != IMAGE_SIZE:
        raise ValueError('Locator checkpoint does not match arm joints or input shape')
    locator = UpperBodyNet().to(device).eval()
    locator.load_state_dict(checkpoint['model_state'])
    locator.requires_grad_(False)
    return locator


class Evidence:
    """Frozen image predictions indexed by pose and camera. No label enters the locator."""
    @torch.no_grad()
    def __init__(self, data, poses, cameras, locator, device):
        self.poses, self.cameras = list(poses), list(cameras)
        inputs = [(pose, camera) for pose in self.poses for camera in self.cameras]
        points, confidence = [], []
        for start in range(0, len(inputs), 24):
            pairs = inputs[start:start + 24]
            images = torch.stack([data.image_tensor(pose, camera) for pose, camera in pairs])
            for pose, camera in pairs:
                data.buffer.pop((pose, camera, IMAGE_SIZE), None)
            images = images.to(device, dtype=torch.float32).div_(127.5).sub_(1.)
            xy, certainty = infer_landmarks(locator, images[:, None])
            points.append(xy[:, 0])
            confidence.append(certainty[:, 0])
        self.points = torch.cat(points).reshape(len(poses), len(cameras), len(ARM_JOINT_NAMES), 2)
        self.confidence = torch.cat(confidence).reshape(len(poses), len(cameras), len(ARM_JOINT_NAMES))
        self.calibration = torch.stack([data.cameras[name] for name in self.cameras]).to(device)
        q, t = zip(*(data.labels[name] for name in self.poses))
        self.q, self.t = torch.stack(q).to(device), torch.stack(t).to(device)

    def batch(self, poses, triple):
        pose_ids = [self.poses.index(name) for name in poses]
        ids = [self.cameras.index(name) for name in triple]
        points = self.points[pose_ids][:, ids]
        confidence = self.confidence[pose_ids][:, ids]
        cameras = self.calibration[ids][None].expand(len(poses), -1, -1)
        return points, confidence, cameras, self.q[pose_ids], self.t[pose_ids], pose_ids


def decode(raw, stats):
    return unpack_pose(raw * stats['target_scale'] + stats['target_mean'], stats['fixed_pose'])


@torch.no_grad()
def score(model, evidence, triples, stats, body):
    model.eval()
    rows = []
    predicted_q, predicted_t = [], []
    donors = list(range(1, len(evidence.poses))) + [0]
    mean_pose = torch.zeros_like(stats['target_mean'])[None].expand(len(evidence.poses), -1)

    def positions(raw):
        return reconstruct_joints(body, *decode(raw, stats))[:, EVAL_JOINTS]

    for triple in triples:
        pixels, confidence, cameras, q, t, _ = evidence.batch(evidence.poses, triple)
        raw = model(pixels, confidence, cameras)
        prediction = decode(raw, stats)
        predicted_q.append(prediction[0].cpu())
        predicted_t.append(prediction[1].cpu())
        actual = reconstruct_joints(body, q, t)[:, EVAL_JOINTS]
        correct = reconstruct_joints(body, *prediction)[:, EVAL_JOINTS]
        wrong = positions(model(pixels[donors], confidence[donors], cameras))
        absent = positions(model(torch.full_like(pixels, .5), torch.zeros_like(confidence), cameras))
        row = image_response(correct, wrong, absent, actual, donors)
        row['training_mean_pose'] = score_points(positions(mean_pose), actual)
        row['camera_ids'] = list(triple)
        rows.append(row)
    return ({'aggregate': aggregate_responses(rows, evidence.poses), 'by_triplet': rows},
            torch.cat(predicted_q), torch.cat(predicted_t))


def assess_roles(data, development, assessment):
    validate_roles(development, data.pose_splits, data.camera_splits)
    if (assessment['pose_ids'] != data.pose_splits['test'] or data.manifest_sha256 != assessment['dataset_manifest_sha256']
            or len(assessment['triplets']) != 4):
        raise ValueError('Assessment pose or dataset changed')
    cameras = [camera for triple in assessment['triplets'] for camera in triple]
    if len(set(cameras)) != 12 or not set(cameras) <= set(data.camera_splits['test']):
        raise ValueError('Assessment cameras must be distinct from training and validation')


def train_variant(model, body, stats, training, validation, plan, folder, steps,
                  interval, seed, lr, weights, identity, mesh=None, allow_resume=False):
    folder.mkdir(parents=True, exist_ok=allow_resume)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=.001)
    pose_rng, camera_rng = Random(seed), Random(seed + 1)
    schedule = []
    for step in range(steps):
        triple = sample_camera_triplet(plan['training_camera_ids'], plan['camera_azimuth_deg'], camera_rng)
        schedule.append((pose_rng.sample(training.poses, 6), triple))
    journal = folder / 'training_state.pt'
    history, start, seconds = [], 0, 0.
    best = None
    if allow_resume and journal.is_file():
        state = torch.load(journal, map_location=training.q.device, weights_only=True)
        if state['identity'] != identity:
            raise ValueError('Training checkpoint identity has changed')
        model.load_state_dict(state['model_state'])
        optimizer.load_state_dict(state['optimizer_state'])
        history, start, seconds, best = state['history'], state['step'], state['seconds'], state['best']
    reference = None
    if weights:
        with torch.no_grad():
            reference = mesh.vertices(training.q, training.t)
    clock = perf_counter()
    running = []

    def checkpoint(step):
        nonlocal best
        result = score(model, validation, plan['validation_triplets'], stats, body)[0]
        aggregate = result['aggregate']
        correct = aggregate['correct']['mean_13_joint_mm']
        swap = aggregate['swapped_vs_original']['mean_13_joint_mm']
        mean = aggregate['training_mean_pose']['mean_13_joint_mm']
        terms = ('total', 'pose', 'joints', *weights)
        losses = dict(zip(terms, np.mean(running, axis=0).tolist())) if running else {}
        elapsed = seconds + perf_counter() - clock
        accepted = correct < mean and swap - correct >= 1.
        history.append({'step': step, 'validation': result, 'loss': losses, 'seconds': elapsed,
                        'passes_stage4_gate': accepted})
        state = {'model_state': copy.deepcopy(model.state_dict()), 'step': step, 'identity': identity,
                 'stats': stats, 'arm_mean': model.mean_joints.detach(), 'validation': result}
        if accepted and (best is None or correct < best['error_mm']):
            best = {**state, 'error_mm': correct}
        write_checkpoint(journal, {**state, 'best': best, 'history': history, 'seconds': elapsed,
                                   'optimizer_state': optimizer.state_dict()})
        atomic_json(folder / 'curve.json', history)
        print(f'{folder.name} step {step} joints {correct:.3f}, wrong {swap:.3f}, mean {mean:.3f} mm, gate={accepted}', flush=True)
        running.clear()

    if not history:
        checkpoint(0)
    for step in range(start + 1, steps + 1):
        model.train()
        pixels, confidence, cameras, q, t, ids = training.batch(*schedule[step - 1])
        output = model(pixels, confidence, cameras)
        pq, pt = decode(output, stats)
        predicted = reconstruct_joints(body, pq, pt)[:, EVAL_JOINTS]
        target = reconstruct_joints(body, q, t)[:, EVAL_JOINTS]
        pose_loss = F.smooth_l1_loss(output, (pack_pose(q, t) - stats['target_mean']) / stats['target_scale'])
        joint_loss = F.smooth_l1_loss(predicted / .05, target / .05)
        extra = {}
        if weights:
            extra = mesh.losses(mesh.vertices(pq, pt), reference[ids])
        losses = [pose_loss, joint_loss, *(extra[name] for name in weights)]
        loss = pose_loss + joint_loss + sum(weights[name] * extra[name] for name in weights)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if not torch.isfinite(loss) or any(parameter.grad is not None and not torch.isfinite(parameter.grad).all()
                                          for parameter in model.parameters()):
            raise ValueError(f'Non-finite gradient or loss in {folder.name} at {step}')
        optimizer.step()
        running.append([float(value.detach()) for value in (loss, *losses)])
        if step % interval == 0 or step == steps:
            checkpoint(step)

    full = torch.load(journal, map_location=training.q.device, weights_only=True)
    final = {key:full[key] for key in ('model_state','step','identity','stats','arm_mean','validation')}
    write_checkpoint(folder / 'weights.pt', final)
    if best is not None and folder.name == 'stage4' and not (folder / 'selected.pt').is_file():
        write_checkpoint(folder / 'selected.pt', best)
    return final, best


def load_pose_weights(path, device):
    checkpoint = torch.load(path, weights_only=True, map_location=device)
    model = ArmPoseFusion(checkpoint['arm_mean']).to(device).eval()
    model.load_state_dict(checkpoint['model_state'])
    return model, checkpoint


def train(args):
    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    device = torch.device(args.device)
    dataset = args.project / 'data/training/multiview_poses_v1'
    development, assessment = read_json(args.plan), read_json(args.assessment)
    data = CrossedViews(args.project, dataset, IMAGE_SIZE)
    assess_roles(data, development, assessment)
    if digest(dataset / 'cameras.json') != assessment['cameras_sha256']:
        raise ValueError('Camera table changed')
    body_file = args.project / 'model/smplx/SMPLX_NEUTRAL.npz'
    chair_file = args.project / 'model/chair.json'
    body, chair = BodyModel(body_file).to(device), read_json(chair_file)
    locator = load_locator(args.locator, device)
    stats, _ = normalization(data, development['train_pose_ids'], device)
    mean_q, mean_t = decode(torch.zeros_like(stats['target_mean'])[None], stats)
    with torch.no_grad():
        indices = [JOINT_INDEX[name] for name in ARM_JOINT_NAMES]
        arm_mean = reconstruct_joints(body, mean_q, mean_t)[0, indices]
    validation_triples = development['validation_triplets']
    train_evidence = Evidence(data, development['train_pose_ids'], development['training_camera_ids'], locator, device)
    val_evidence = Evidence(data, development['validation_pose_ids'], sorted({c for t in validation_triples for c in t}), locator, device)
    identity = {'plan_sha256': digest(args.plan), 'assessment_sha256': digest(args.assessment),
                'locator_sha256': digest(args.locator), 'body_sha256': digest(body_file),
                'chair_sha256': digest(chair_file), 'torch': str(torch.__version__), 'device': str(device),
                'code_sha256': {name: digest(Path(__file__).with_name(name)) for name in
                    ('phase45_study.py','arm_pose_fusion.py','mesh_training.py','phase45_eval.py')}}
    print(f'Cached {len(train_evidence.poses)} poses × {len(train_evidence.cameras)} train cameras', flush=True)
    model = ArmPoseFusion(arm_mean).to(device)
    out = args.output
    _, selected = train_variant(model, body, stats, train_evidence, val_evidence, development,
          out / 'stage4', args.stage4_steps, 150, SEED, .001, {},
          {**identity, 'phase':'stage4', 'steps':args.stage4_steps}, allow_resume=args.resume)
    if selected is None:
        atomic_json(out / 'stage4_gate.json', {'passed':False, 'basis':'development correct < prior and wrong minus correct >= 1 mm'})
        print('Stage 4 validation gate did not pass', flush=True)
        return
    gate = {'passed':True, 'selected_step': selected['step'], 'validation': selected['validation']['aggregate'],
            'source_sha256': digest(out / 'stage4/selected.pt')}
    atomic_json(out / 'stage4_gate.json', gate)
    mesh = MeshTraining(body, chair).to(device)
    for name, weights in VARIANTS.items():
        model.load_state_dict(selected['model_state'])
        train_variant(model, body, stats, train_evidence, val_evidence, development, out / name,
                      args.stage5_steps, 100, SEED + 2025, .0003, weights,
                      {**identity, 'phase': name, 'steps':args.stage5_steps, 'loss_weights': weights,
                       'source_sha256': gate['source_sha256']}, mesh, allow_resume=args.resume)

    # Reserved pose labels and images are used only after stage 4 selection and all stage 5 training.
    data.load_targets('test')
    triples = assessment['triplets']
    assessment_evidence = Evidence(data, assessment['pose_ids'], sorted({c for t in triples for c in t}), locator, device)
    demo = out / 'demo'
    demo.mkdir(exist_ok=True)
    demo_pose, demo_cameras = assessment['demo']['pose_id'], assessment['demo']['camera_ids']
    demo_index = triples.index(demo_cameras) * len(assessment['pose_ids']) + assessment['pose_ids'].index(demo_pose)
    input_folder = demo / 'input'
    (input_folder / 'images').mkdir(parents=True, exist_ok=True)
    for camera in demo_cameras:
        shutil.copy2(data.image_path(demo_pose, camera), input_folder/'images'/f'{camera}.png')
    atomic_json(input_folder / 'cameras.json', [data.records[camera] for camera in demo_cameras])
    ref_q, ref_t = assessment_evidence.q.cpu(), assessment_evidence.t.cpu()
    export_body = body if device.type == 'cpu' else BodyModel(body_file)
    ref_vertices, ref_joints = export_body(ref_q[demo_index % len(ref_q)], ref_t[demo_index % len(ref_t)])
    np.savez_compressed(demo/'reference.npz', vertices=ref_vertices.cpu().numpy(), faces=body.faces,
                        joints_m=ref_joints.cpu().numpy())
    results = {}
    filenames = {'stage4':out/'stage4/selected.pt', **{name:out/name/'weights.pt' for name in VARIANTS}}
    for name, filename in filenames.items():
        model, saved = load_pose_weights(filename, device)
        scored, q, t = score(model, assessment_evidence, triples, stats, body)
        full = mesh_metrics(body, chair, q, t, ref_q, ref_t, assessment['pose_ids'], triples)
        results[name] = {'source_weights_sha256':digest(filename), 'step':saved['step'],
                         'pose':scored, 'geometry':full}
        save_estimate(demo/name, export_body, chair, q[demo_index], t[demo_index],
                      ref_q[demo_index % len(ref_q)], ref_t[demo_index % len(ref_t)])
        print('Assessment', name, scored['aggregate']['correct']['mean_13_joint_mm'], flush=True)
    atomic_json(out / 'evaluation.json', {'complete':True, 'identity':identity, 'stage4_gate':gate,
                                         'assessment':assessment, 'variants':results})


@torch.no_grad()
def predict(args):
    torch.set_num_threads(4)
    locator = load_locator(args.locator, 'cpu')
    model, checkpoint = load_pose_weights(args.weights, 'cpu')
    example = load_example(args.case, image_size=IMAGE_SIZE)
    pixels, confidence = infer_landmarks(locator, example['images'][None])
    q, t = decode(model(pixels, confidence, example['cameras'][None]), checkpoint['stats'])
    body = BodyModel(args.project / 'model/smplx/SMPLX_NEUTRAL.npz')
    v, j = body(q[0], t[0])
    args.output.mkdir(parents=True, exist_ok=False)
    save_pose(args.output/'pose.npz', q[0].numpy(), t[0].numpy())
    np.savez_compressed(args.output/'mesh.npz', vertices=v.numpy(), faces=body.faces, joints_m=j.numpy())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest='mode', required=True)
    fit = modes.add_parser('train')
    photo = modes.add_parser('predict')
    for sub in (fit, photo):
        sub.add_argument('--project', type=Path, default=PROJECT)
        sub.add_argument('--locator', type=Path, required=True)
        sub.add_argument('--output', type=Path, required=True)
    fit.add_argument('--plan', type=Path, required=True)
    fit.add_argument('--assessment', type=Path, required=True)
    fit.add_argument('--stage4-steps', type=int, default=1800)
    fit.add_argument('--stage5-steps', type=int, default=600)
    fit.add_argument('--device', choices=('cpu','cuda'), default='cpu')
    fit.add_argument('--resume', action='store_true')
    photo.add_argument('--weights', type=Path, required=True)
    photo.add_argument('--case', type=Path, required=True)
    args = parser.parse_args()
    if args.mode == 'train':
        if min(args.stage4_steps, args.stage5_steps) < 1:
            parser.error('Both training budgets must be positive')
        train(args)
    else:
        predict(args)


if __name__ == '__main__':
    main()
