"""Reconstruct one three-view case with the trained hip-and-foot correction."""
import argparse
from pathlib import Path

import numpy as np
import torch

from azimuth.body import save_pose
from azimuth.training.arm_pose_fusion import infer_landmarks
from azimuth.training.pose_data import load_example

if __package__:
    from .contact_optimization import CorrectedPose, IMAGE_SIZE, PROJECT, decode, fingerprint, runtime
    from .hip_contact_corrector import HipContactCorrector
else:
    from contact_optimization import CorrectedPose, IMAGE_SIZE, PROJECT, decode, fingerprint, runtime
    from hip_contact_corrector import HipContactCorrector


@torch.no_grad()
def run(args):
    body, _, locator, base, stats, mesh, identity = runtime(args)
    saved = torch.load(args.weights, weights_only=True, map_location='cpu')
    identity['hip_corrector_sha256'] = fingerprint(Path(__file__).with_name('hip_contact_corrector.py'))
    material = ('baseline_sha256','locator_sha256','body_sha256','chair_sha256',
                'corrector_sha256','hip_corrector_sha256')
    if any(identity[key] != saved['identity'][key] for key in material):
        raise ValueError('Correction weights need their original geometry and models')
    head = HipContactCorrector(mesh).eval()
    head.load_state_dict(saved['model_state'])
    model = CorrectedPose(base, stats, mesh, head).eval()
    photos = load_example(args.case, image_size=IMAGE_SIZE)
    landmarks, confidence = infer_landmarks(locator, photos['images'][None])
    pose, position = decode(model(landmarks, confidence, photos['cameras'][None]), stats)
    v, joints = body(pose[0], position[0])
    args.output.mkdir(parents=True, exist_ok=False)
    save_pose(args.output/'pose.npz', pose[0].numpy(), position[0].numpy())
    np.savez_compressed(args.output/'mesh.npz', vertices=v.numpy(), faces=body.faces, joints_m=joints.numpy())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', type=Path, default=PROJECT)
    for name in ('locator','baseline','weights','case','output'):
        parser.add_argument('--'+name, type=Path, required=True)
    run(parser.parse_args())
