"""Score the earlier geometry pilot's six arm heatmaps on the landmark protocol."""

import argparse
from pathlib import Path

import torch

from azimuth.body import BodyModel
from azimuth.case import read_json
from azimuth.training.geometry_pilot import read_model
from azimuth.training.pose_net import unpack_pose
from azimuth.training.pose_train import reconstruct_joints
from azimuth.training.train_views import CrossedViews, atomic_json, normalization
from upper_body_study import Capture, IMAGE_SIZE, POINT_IDS, VIS_IDS, digest
from upper_body_metrics import summarize


@torch.no_grad()
def evaluate(project, plan_path, checkpoint_path):
    plan = read_json(plan_path)
    dataset = project / 'data/training/multiview_poses_v1'
    if (digest(dataset / 'manifest.json') != plan['dataset_manifest_sha256']
            or digest(dataset / 'cameras.json') != plan['cameras_sha256']):
        raise ValueError('Dataset or camera manifest differs from the landmark protocol')
    data = CrossedViews(project, dataset, IMAGE_SIZE)
    body = BodyModel(project / 'model/smplx/SMPLX_NEUTRAL.npz')
    chair = read_json(project / 'model/chair.json')
    camera_ids = list(dict.fromkeys(camera for triple in plan['validation_triplets'] for camera in triple))
    capture = Capture(data, plan['validation_pose_ids'], camera_ids, body, chair)
    triple_indices = [tuple(camera_ids.index(camera) for camera in triple) for triple in plan['validation_triplets']]

    model, checkpoint = read_model(checkpoint_path)
    if checkpoint['architecture'] != 'geometry' or checkpoint['epoch'] != 300:
        raise ValueError('Expected the completed 300-step geometry model')
    if tuple(checkpoint['image_size']) != IMAGE_SIZE or checkpoint['training_pose_ids'] != plan['train_pose_ids']:
        raise ValueError('The older model used a different image size or training pose set')
    shape = (len(capture.poses), len(camera_ids), len(POINT_IDS))
    images = capture.images.reshape(*shape[:2], 3, IMAGE_SIZE[1], IMAGE_SIZE[0])
    points = torch.empty((*shape, 2))
    confidence = torch.empty(shape)
    for triple in triple_indices:
        ids = list(triple)
        inputs = images[:, ids].float().div_(127.5).sub_(1.)
        cameras = capture.cameras[ids].expand(len(capture.poses), -1, -1)
        _, auxiliary = model(inputs, cameras, return_geometry=True)
        points[:, ids] = auxiliary['pixels'][..., VIS_IDS, :]
        confidence[:, ids] = auxiliary['confidence_logits'][..., VIS_IDS].sigmoid()

    stats, _ = normalization(data, plan['train_pose_ids'], 'cpu')
    q, t = unpack_pose(stats['target_mean'], stats['fixed_pose'])
    mean_joints = reconstruct_joints(body, q[None], t[None])[0, POINT_IDS]
    values = (points, confidence, capture.pixels, capture.visible, capture.cameras, capture.joints,
              mean_joints, triple_indices, capture.poses, camera_ids, IMAGE_SIZE)
    return {
        'description': 'Historical 300-step joint+pose geometry model, original global heatmap decoder.',
        'comparability': 'Same held-out images and six joints; training budget and model architecture differ.',
        'checkpoint_sha256': digest(checkpoint_path),
        'protocol_sha256': digest(plan_path),
        'shared_confidence_threshold': summarize(*values, confidence_threshold=.5),
        'historical_confidence_threshold': summarize(*values, confidence_threshold=.2)['three_dimensional'],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', type=Path, required=True)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    report = evaluate(args.project, args.plan, args.checkpoint)
    atomic_json(args.output, report)


if __name__ == '__main__':
    main()
