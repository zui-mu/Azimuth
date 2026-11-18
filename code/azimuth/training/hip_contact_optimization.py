"""Train a small hip and foot correction with clearance and seat supervision."""

import argparse
from pathlib import Path
from random import Random

import numpy as np
import torch
from torch.nn import functional as F

from azimuth.body import JOINT_INDEX
from azimuth.case import read_json
from azimuth.training.arm_pose_fusion import ARM_JOINT_NAMES
from azimuth.training.camera_curriculum import sample_camera_triplet
from azimuth.training.geometry_pilot import validate_roles
from azimuth.training.phase45_study import Evidence, write_checkpoint
from azimuth.training.pose_train import EVAL_JOINTS, reconstruct_joints
from azimuth.training.train_views import CrossedViews, atomic_json, save_estimate

if __package__:
    from .contact_optimization import (CorrectedPose, IMAGE_SIZE, PROJECT, SEED, capture, decode,
                                       decision, evaluate, fingerprint, load_plan, runtime)
    from .hip_contact_corrector import HipContactCorrector, HIP_PITCH_JOINTS
else:
    from contact_optimization import (CorrectedPose, IMAGE_SIZE, PROJECT, SEED, capture, decode,
                                      decision, evaluate, fingerprint, load_plan, runtime)
    from hip_contact_corrector import HipContactCorrector, HIP_PITCH_JOINTS


def train(args):
    body, chair, locator, base, stats, mesh, identity = runtime(args)
    dataset = args.project / 'data/training/multiview_poses_v1'
    data = CrossedViews(args.project, dataset, IMAGE_SIZE)
    plan = read_json(args.plan)
    validate_roles(plan, data.pose_splits, data.camera_splits)
    reg, fresh = read_json(args.regression), read_json(args.fresh)
    r, f = (load_plan(dataset/'manifest.json', dataset/'cameras.json', p, plan) for p in (reg, fresh))
    if r & f or fingerprint(dataset/'manifest.json') != plan['dataset_manifest_sha256']:
        raise ValueError('Expected frozen disjoint evaluation roles')
    identity.update(plan_sha256=fingerprint(args.plan), regression_sha256=fingerprint(args.regression),
                    fresh_sha256=fingerprint(args.fresh), extra_trainer_sha256=fingerprint(Path(__file__)),
                    hip_corrector_sha256=fingerprint(Path(__file__).with_name('hip_contact_corrector.py')),
                    steps=600, clearance_m=.00035, seed=SEED)
    args.output.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(SEED)
    train_frames = Evidence(data, plan['train_pose_ids'], plan['training_camera_ids'], locator, 'cpu')
    val_frames = capture(data, plan['validation_pose_ids'], plan['validation_triplets'], locator)
    with torch.no_grad():
        reference = mesh.vertices(train_frames.q, train_frames.t)
        base_validation = evaluate(base, body, chair, stats, val_frames, plan['validation_triplets'])[0]
    head = HipContactCorrector(mesh)
    model = CorrectedPose(base, stats, mesh, head)
    optimizer = torch.optim.AdamW(head.parameters(), lr=.001, weight_decay=.001)
    pose_rng, camera_rng = Random(SEED), Random(SEED + 1)
    history, running = [], []
    for step in range(1, 601):
        poses = pose_rng.sample(train_frames.poses, 6)
        triple = sample_camera_triplet(plan['training_camera_ids'], plan['camera_azimuth_deg'], camera_rng)
        images, confidence, cameras, q, t, indices = train_frames.batch(poses, triple)
        with torch.no_grad():
            source_q, source_t = decode(base(images, confidence, cameras), stats)
            source_v = mesh.vertices(source_q, source_t)
            gt_joints = reconstruct_joints(body, q, t)[:, EVAL_JOINTS]
        head.train()
        pose, translation = head(source_q, source_t, source_v)
        updated = mesh.vertices(pose, translation)
        points = reconstruct_joints(body, pose, translation)[:, EVAL_JOINTS]
        term = mesh.losses(updated, reference[indices])
        joint_loss = F.smooth_l1_loss(points / .05, gt_joints / .05)
        angle = ((pose - source_q)[:, list(HIP_PITCH_JOINTS), 0] / np.deg2rad(1.)).square().mean()
        depth = (mesh.floor_z + .00035 - updated[..., 2].amin(dim=1)).relu()
        clearance = (depth / .003).square().mean()
        loss = (joint_loss + .25*term['mesh'] + .01*angle + .8*term['chair_penetration']
                + .8*term['floor_penetration'] + .35*term['seat_contact'] + .6*term['sole_contact'] + .2*clearance)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if not torch.isfinite(loss) or any(p.grad is not None and not torch.isfinite(p.grad).all() for p in head.parameters()):
            raise ValueError(f'Nonfinite geometry or gradient at step {step}')
        optimizer.step()
        running.append([float(value.detach()) for value in (loss, joint_loss, clearance)])
        if step % 150 == 0:
            current = evaluate(model, body, chair, stats, val_frames, plan['validation_triplets'])[0]
            geometry = current['geometry']['summary']
            history.append({'step':step, 'losses': dict(zip(('total','joints','clearance'),np.mean(running,axis=0).tolist())),
                            'validation_pose':current['pose']['aggregate'], 'validation_geometry':geometry})
            write_checkpoint(args.output/'training_state.pt', {'step':step,'identity':identity, 'state':head.state_dict(),
                             'optimizer_state':optimizer.state_dict(),'history':history})
            print(step, geometry['ground_penetration_cases_over_0_1_mm'], geometry['chair_intersection_cases'],
                  geometry['foot_contact']['predicted_contact_count'], flush=True)
            running.clear()
    judge = decision(current, base_validation)
    seat = lambda row: row['geometry']['summary']['seat_contact']['gap_mae_observed_mm']
    judge['checks']['seat_gap_mae_delta_at_most_0_5_mm'] = seat(current) - seat(base_validation) <= .5
    judge['passed'] = all(judge['checks'].values())
    atomic_json(args.output/'validation.json', {'decision':judge, 'model':current})
    atomic_json(args.output/'curve.json', history)
    write_checkpoint(args.output/'weights.pt', {'step':600, 'identity':identity, 'model_state':head.state_dict()})
    data.load_targets('test')
    reports = {}
    for key, selection in (('regression',reg),('new_cameras',fresh)):
        evidence = capture(data, selection['pose_ids'], selection['triplets'], locator)
        result, pq, pt = evaluate(model, body, chair, stats, evidence, selection['triplets'])
        _, bq, bt = score_frozen(base, body, stats, evidence, selection['triplets'])
        arm = [JOINT_INDEX[name] for name in ARM_JOINT_NAMES]
        delta = pq - bq
        pitch = delta[:, list(HIP_PITCH_JOINTS), 0].abs().amax(dim=0).rad2deg().tolist()
        delta[:, list(HIP_PITCH_JOINTS), 0] = 0
        old_arm = reconstruct_joints(body, bq, bt)[:, arm]
        new_arm = reconstruct_joints(body, pq, pt)[:, arm]
        assert torch.equal(delta, torch.zeros_like(delta)) and torch.equal(bt,pt) and torch.equal(old_arm,new_arm)
        result['preservation'] = {'max_arm_joint_displacement_mm':0.,'translation_exact':True,
                                  'fixed_parameters_exact':True,'max_native_pitch_delta_degrees':pitch}
        reports[key] = {'pose_ids':selection['pose_ids'],'triplets':selection['triplets'],'model':result}
        if key == 'regression':
            demonstration = selection['demo']
            p = evidence.poses.index(demonstration['pose_id'])
            row = p + len(evidence.poses) * selection['triplets'].index(demonstration['camera_ids'])
            save_estimate(args.output/'demo',body,chair,pq[row],pt[row],evidence.q[p],evidence.t[p])
    atomic_json(args.output/'evaluation.json', {'complete':True,'identity':identity,'validation':judge,'assessment':reports})


def score_frozen(base, body, stats, evidence, triples):
    from azimuth.training.phase45_study import score
    return score(base, evidence, triples, stats, body)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', type=Path, default=PROJECT)
    for name in ('locator','baseline','output','plan','regression','fresh'):
        parser.add_argument('--'+name, type=Path, required=True)
    train(parser.parse_args())
