"""Train and evaluate bounded contact correction for the frozen Azimuth pose model."""

import argparse
from hashlib import sha256
from pathlib import Path
from random import Random
import shutil
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from azimuth.body import BodyModel, JOINT_INDEX, save_pose
from azimuth.case import read_json
from azimuth.training.arm_pose_fusion import ARM_JOINT_NAMES, infer_landmarks
from azimuth.training.camera_curriculum import sample_camera_triplet
from azimuth.training.geometry_pilot import validate_roles
from azimuth.training.mesh_training import MeshTraining
from azimuth.training.phase45_eval import mesh_metrics
from azimuth.training.phase45_study import Evidence, load_locator, load_pose_weights, score, write_checkpoint
from azimuth.training.pose_data import load_example
from azimuth.training.pose_net import pack_pose, unpack_pose
from azimuth.training.pose_train import EVAL_JOINTS, reconstruct_joints
from azimuth.training.train_views import CrossedViews, atomic_json, save_estimate

if __package__:
    from .contact_corrector import ContactCorrector
else:
    from contact_corrector import ContactCorrector


PROJECT = Path(__file__).resolve().parents[3]
SEED = 2026
IMAGE_SIZE = (192, 144)
CONTACT_LOSSES = {'chair_penetration': .4, 'floor_penetration': .8, 'seat_contact': .2, 'sole_contact': .6}
MODES = {'bounded_pose': {}, 'bounded_contact': CONTACT_LOSSES}


def fingerprint(path):
    return sha256(path.read_bytes()).hexdigest()


def decode(raw, stats):
    return unpack_pose(raw * stats['target_scale'] + stats['target_mean'], stats['fixed_pose'])


class CorrectedPose(nn.Module):
    """Preserve the frozen estimate and apply only the trained native pitch changes."""
    def __init__(self, base, stats, mesh, corrector):
        super().__init__()
        self.base = base
        self.stats = stats
        self.mesh = mesh
        self.corrector = corrector

    def forward(self, pixels, confidence, cameras):
        with torch.no_grad():
            raw = self.base(pixels, confidence, cameras)
            q, t = decode(raw, self.stats)
            vertices = self.mesh.vertices(q, t)
        adjusted_q, adjusted_t = self.corrector(q, t, vertices)
        shift = pack_pose(adjusted_q, adjusted_t) - pack_pose(q, t)
        return raw + shift / self.stats['target_scale']


def load_plan(manifest, records, reference, validation):
    if (reference['dataset_manifest_sha256'] != fingerprint(manifest)
            or reference['cameras_sha256'] != fingerprint(records)):
        raise ValueError('Assessment calibration or dataset manifest changed')
    split = read_json(manifest)
    ids = [camera for triple in reference['triplets'] for camera in triple]
    if (reference['pose_ids'] != split['pose_splits']['test'] or len(ids) != len(set(ids))
            or any(len(triple) != 3 for triple in reference['triplets'])
            or not set(ids) <= set(split['camera_splits']['test'])
            or set(ids) & set(validation['training_camera_ids'])):
        raise ValueError('Assessment cameras and poses must be in the canonical held-out roles')
    return set(ids)


def capture(data, poses, triples, locator):
    return Evidence(data, poses, sorted({camera for triple in triples for camera in triple}), locator, 'cpu')


@torch.no_grad()
def evaluate(model, body, chair, stats, evidence, triples):
    pose, q, t = score(model, evidence, triples, stats, body)
    geometry = mesh_metrics(body, chair, q, t, evidence.q, evidence.t, evidence.poses, triples)
    return {'pose': pose, 'geometry': geometry}, q, t


def decision(candidate, base):
    their_pose, base_pose = (r['pose']['aggregate']['correct']['mean_13_joint_mm'] for r in (candidate, base))
    new, old = (r['geometry']['summary'] for r in (candidate, base))
    rules = {'joint_error_delta_at_most_0_4_mm': their_pose - base_pose <= .4,
             'mesh_error_delta_at_most_1_mm': new['mesh_mpvpe_mm'] - old['mesh_mpvpe_mm'] <= 1.,
             'chair_cases_nonincreasing': new['chair_intersection_cases'] <= old['chair_intersection_cases'],
             'floor_cases_decrease': new['ground_penetration_cases_over_0_1_mm'] < old['ground_penetration_cases_over_0_1_mm'],
             'foot_gap_mae_decreases': new['foot_contact']['gap_mae_observed_mm'] < old['foot_contact']['gap_mae_observed_mm']}
    return {'passed': all(rules.values()), 'checks': rules}


def train_branch(name, options, body, mesh, base, stats, chair, training, validation, plan, output, identity):
    output.mkdir(parents=True, exist_ok=options.resume)
    torch.manual_seed(SEED)
    head = ContactCorrector(mesh)
    model = CorrectedPose(base, stats, mesh, head)
    optimizer = torch.optim.AdamW(head.parameters(), lr=.001, weight_decay=.001)
    terms = MODES[name]
    state_path = output / 'training_state.pt'
    config = {**identity, 'variant': name, 'steps': options.steps, 'seed': SEED,
              'vertex_weight': .25, 'correction_weight': .01, 'contact_weights': terms}
    history, resumed_step, previous_seconds = [], 0, 0.
    if options.resume and state_path.is_file():
        state = torch.load(state_path, weights_only=True, map_location='cpu')
        if state['identity'] != config:
            raise ValueError('Checkpoint belongs to a different run')
        head.load_state_dict(state['model_state'])
        optimizer.load_state_dict(state['optimizer_state'])
        history, resumed_step, previous_seconds = state['history'], state['step'], state['seconds']
    rng, camera_rng = Random(SEED), Random(SEED + 1)
    schedule = [(rng.sample(training.poses, 6), sample_camera_triplet(plan['training_camera_ids'],
                plan['camera_azimuth_deg'], camera_rng)) for _ in range(options.steps)]
    with torch.no_grad():
        references = mesh.vertices(training.q, training.t)
    total = []
    started = perf_counter()

    def snapshot(step):
        result, _, _ = evaluate(model, body, chair, stats, validation, plan['validation_triplets'])
        metrics = result['geometry']['summary']
        elapsed = previous_seconds + perf_counter() - started
        labels = ('total', 'joints', 'mesh', 'correction', *terms)
        losses = dict(zip(labels, np.mean(total, axis=0).tolist())) if total else {}
        history.append({'step': step, 'losses': losses, 'seconds': elapsed,
                        'validation_pose': result['pose']['aggregate'], 'validation_geometry':metrics})
        write_checkpoint(state_path, {'step':step,'model_state':head.state_dict(),'optimizer_state':optimizer.state_dict(),
                     'identity':config,'history':history,'seconds':elapsed})
        atomic_json(output / 'curve.json', history)
        print(f"{name} step {step}: {metrics['ground_penetration_cases_over_0_1_mm']} floor cases, "
              f"{metrics['foot_contact']['predicted_contact_count']} foot sites, losses {losses}", flush=True)
        total.clear()

    if not history:
        snapshot(0)
    for step in range(resumed_step + 1, options.steps + 1):
        head.train()
        xy, confidence, cameras, q, t, indices = training.batch(*schedule[step - 1])
        with torch.no_grad():
            raw = base(xy, confidence, cameras)
            initial_q, initial_t = decode(raw, stats)
            initial_verts = mesh.vertices(initial_q, initial_t)
            reference_joints = reconstruct_joints(body, q, t)[:, EVAL_JOINTS]
        pq, pt = head(initial_q, initial_t, initial_verts)
        predicted_joints = reconstruct_joints(body, pq, pt)[:, EVAL_JOINTS]
        joint_loss = F.smooth_l1_loss(predicted_joints / .05, reference_joints / .05)
        mesh_loss = mesh.losses(mesh.vertices(pq, pt), references[indices])
        correction = ((pq - initial_q)[:, [4, 5, 7, 8, 10, 11], 0] / np.deg2rad(1.)).square().mean()
        loss = joint_loss + .25 * mesh_loss['mesh'] + .01 * correction
        loss = loss + sum(scale * mesh_loss[term] for term, scale in terms.items())
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if not torch.isfinite(loss) or any(p.grad is not None and not torch.isfinite(p.grad).all()
                                           for p in head.parameters()):
            raise ValueError(f'Nonfinite correction loss or gradient in {name}, step {step}')
        optimizer.step()
        total.append([float(value.detach()) for value in (loss, joint_loss, mesh_loss['mesh'], correction,
                     *(mesh_loss[key] for key in terms))])
        if step % 150 == 0 or step == options.steps:
            snapshot(step)
    write_checkpoint(output / 'weights.pt', {'model_state':head.state_dict(), 'identity':config, 'step':options.steps})
    return model


def runtime(args):
    torch.set_num_threads(4)
    body_path = args.project / 'model/smplx/SMPLX_NEUTRAL.npz'
    chair_path = args.project / 'model/chair.json'
    body, chair = BodyModel(body_path), read_json(chair_path)
    locator = load_locator(args.locator, 'cpu')
    baseline, checkpoint = load_pose_weights(args.baseline, 'cpu')
    baseline.requires_grad_(False)
    mesh = MeshTraining(body, chair)
    identity = {'baseline_sha256':fingerprint(args.baseline),'locator_sha256':fingerprint(args.locator),
                'body_sha256':fingerprint(body_path),'chair_sha256':fingerprint(chair_path),
                'trainer_sha256':fingerprint(Path(__file__)),
                'corrector_sha256':fingerprint(Path(__file__).with_name('contact_corrector.py')),
                'torch': str(torch.__version__)}
    return body, chair, locator, baseline, checkpoint['stats'], mesh, identity


def train(args):
    body, chair, locator, base, stats, mesh, identity = runtime(args)
    dataset = args.project / 'data/training/multiview_poses_v1'
    data = CrossedViews(args.project, dataset, IMAGE_SIZE)
    plan = read_json(args.plan)
    validate_roles(plan, data.pose_splits, data.camera_splits)
    if (fingerprint(dataset/'manifest.json') != plan['dataset_manifest_sha256']
            or fingerprint(dataset/'cameras.json') != plan['cameras_sha256']):
        raise ValueError('Development dataset changed')
    reg = read_json(args.regression)
    fresh = read_json(args.fresh)
    reg_ids, fresh_ids = (load_plan(dataset/'manifest.json', dataset/'cameras.json', p, plan)
                          for p in (reg, fresh))
    if reg_ids & fresh_ids:
        raise ValueError('Regression and new assessment cameras must be disjoint')
    identity.update(plan_sha256=fingerprint(args.plan), regression_sha256=fingerprint(args.regression),
                    fresh_sha256=fingerprint(args.fresh), previous_contact_sha256=fingerprint(args.previous))
    train_frames = Evidence(data, plan['train_pose_ids'], plan['training_camera_ids'], locator, 'cpu')
    val_frames = capture(data, plan['validation_pose_ids'], plan['validation_triplets'], locator)
    args.output.mkdir(parents=True, exist_ok=args.resume)
    base_validation = evaluate(base, body, chair, stats, val_frames, plan['validation_triplets'])[0]
    predictions = {name:train_branch(name, args, body, mesh, base, stats, chair, train_frames, val_frames,
                                    plan, args.output/name, identity) for name in MODES}
    validation = {'frozen':base_validation}
    validation.update({name:evaluate(model, body, chair, stats, val_frames, plan['validation_triplets'])[0]
                       for name, model in predictions.items()})
    gate = decision(validation['bounded_contact'], validation['frozen'])
    atomic_json(args.output / 'validation.json', {'decision':gate, 'models':validation})
    print('Validation decision', gate, flush=True)

    previous, previous_meta = load_pose_weights(args.previous, 'cpu')
    if any(not torch.equal(stats[name], previous_meta['stats'][name]) for name in stats):
        raise ValueError('Historical benchmark parameters use a different normalization')
    variants = {'frozen':base, 'previous_contact':previous, **predictions}
    score_sets = {'regression':reg, 'new_cameras':fresh}
    demo = args.output / 'demo'
    demo_input = demo / 'input'
    (demo_input / 'images').mkdir(parents=True, exist_ok=True)
    data.load_targets('test')
    reports = {}
    for key, evaluation in score_sets.items():
        poses, triples = evaluation['pose_ids'], evaluation['triplets']
        evidence = capture(data, poses, triples, locator)
        reports[key] = {'pose_ids':poses, 'triplets':triples, 'models':{}}
        ref_q, ref_t = evidence.q, evidence.t
        demo_pose = evaluation['demo']['pose_id']
        demo_cameras = evaluation['demo']['camera_ids']
        pose_index = poses.index(demo_pose)
        index = triples.index(demo_cameras) * len(poses) + pose_index
        if key == 'regression':
            for camera in demo_cameras:
                shutil.copy2(data.image_path(demo_pose, camera), demo_input/'images'/f'{camera}.png')
            atomic_json(demo_input / 'cameras.json', [data.records[camera] for camera in demo_cameras])
            v, _ = body(ref_q[pose_index], ref_t[pose_index])
            np.savez_compressed(demo/'reference.npz', vertices=v.numpy(), faces=body.faces)
            atomic_json(demo/'selection.json', {'pose_id': demo_pose, 'camera_ids': demo_cameras, 'row':index})
        frozen_q, frozen_t = None, None
        for name, model in variants.items():
            result, q, t = evaluate(model, body, chair, stats, evidence, triples)
            if name == 'frozen':
                frozen_q, frozen_t = q, t
            if name in MODES:
                mutable = [4, 5, 7, 8, 10, 11]
                shift = q - frozen_q
                shift[:, mutable, 0] = 0
                assert torch.equal(shift, torch.zeros_like(shift)) and torch.equal(t, frozen_t)
                arm_ids = [JOINT_INDEX[arm] for arm in ARM_JOINT_NAMES]
                old_arm = reconstruct_joints(body, frozen_q, frozen_t)[:, arm_ids]
                new_arm = reconstruct_joints(body, q, t)[:, arm_ids]
                arm_move = float((new_arm-old_arm).norm(dim=-1).max()) * 1000.
                result['preservation'] = {'fixed_parameters_exact':True,'translation_exact':True,
                    'max_arm_joint_displacement_mm':arm_move,
                    'max_native_pitch_delta_degrees': (q[:, mutable, 0] - frozen_q[:, mutable, 0]).abs().amax(0).rad2deg().tolist()}
            reports[key]['models'][name] = result
            if key == 'regression':
                save_estimate(demo/name, body, chair, q[index], t[index], ref_q[pose_index], ref_t[pose_index])
        print('Assessment', key, {name:item['geometry']['summary']['ground_penetration_cases_over_0_1_mm']
                                 for name,item in reports[key]['models'].items()}, flush=True)
    atomic_json(args.output / 'evaluation.json', {'complete':True,'identity':identity, 'steps_per_variant':args.steps,
                 'validation':gate,'assessment':reports})


@torch.no_grad()
def predict(args):
    body, _, locator, base, stats, mesh, identity = runtime(args)
    saved = torch.load(args.weights, map_location='cpu', weights_only=True)
    if any(saved['identity'][key] != identity[key] for key in (
            'baseline_sha256','locator_sha256','body_sha256','chair_sha256','corrector_sha256')):
        raise ValueError('Model and contact correction sources do not match')
    head = ContactCorrector(mesh).eval()
    head.load_state_dict(saved['model_state'])
    model = CorrectedPose(base, stats, mesh, head).eval()
    example = load_example(args.case, image_size=IMAGE_SIZE)
    point, confidence = infer_landmarks(locator, example['images'][None])
    q, t = decode(model(point, confidence, example['cameras'][None]), stats)
    v, j = body(q[0], t[0])
    args.output.mkdir(parents=True, exist_ok=False)
    save_pose(args.output/'pose.npz', q[0].numpy(), t[0].numpy())
    np.savez_compressed(args.output/'mesh.npz', vertices=v.numpy(), faces=body.faces, joints_m=j.numpy())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest='mode', required=True)
    fit, photo = modes.add_parser('train'), modes.add_parser('predict')
    for child in (fit, photo):
        child.add_argument('--project', type=Path, default=PROJECT)
        for name in ('locator','baseline','output'):
            child.add_argument('--'+name, type=Path, required=True)
    for name in ('plan','regression','fresh','previous'):
        fit.add_argument('--'+name, type=Path, required=True)
    fit.add_argument('--steps', type=int, default=600)
    fit.add_argument('--resume', action='store_true')
    photo.add_argument('--case', type=Path, required=True)
    photo.add_argument('--weights', type=Path, required=True)
    args = parser.parse_args()
    if args.mode == 'train':
        if args.steps < 1:
            parser.error('Expected positive step count')
        train(args)
    else:
        predict(args)


if __name__ == '__main__':
    main()
