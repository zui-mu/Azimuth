"""Forward-only new-camera check and independent public prediction of six inputs."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from hashlib import sha256

import numpy as np
import torch
from azimuth.training.image_diagnostic import evaluate_fixed, validate_probe_source
from azimuth.body import BodyModel
from azimuth.training.pose_train import read_checkpoint
from azimuth.training.train_views import CrossedViews, atomic_json

stage = Path(__file__).resolve().parent
project = Path('E:/Coding/personal/Azimuth')
dataset = project / 'data/training/multiview_poses_v1'
run = stage / 'fixed_camera'
torch.set_num_threads(4)
torch.use_deterministic_algorithms(True)
selection = json.loads((stage / 'selection.json').read_text())
probe = json.loads((stage / 'checkpoint_probe/checkpoint_probe.json').read_text())
data = CrossedViews(project, dataset)
body = BodyModel(project / 'model/smplx/SMPLX_NEUTRAL.npz')
model, config = read_checkpoint(run / 'rgb/weights.pt')
source_config = torch.load(project / 'outputs/training/rgb_pose_expansion_train24/rgb/weights.pt', weights_only=True)
validate_probe_source(source_config, data.pose_splits['train'], data.manifest_sha256)
triplets = probe['broader_training_camera_triplets']
assert all(camera in data.camera_splits['train'] for triple in triplets for camera in triple)
assert all(set(triple).isdisjoint(selection['camera_ids']) for triple in triplets)
rows = []
for triple in triplets:
    batch = data.batch([(pose, triple) for pose in selection['pose_ids']], 'cpu')
    rows.append({'cameras': triple, 'response': evaluate_fixed(model, batch, config, body)})
transfer = {'scope': 'same six TRAIN poses; eight predeclared TRAIN-camera triples absent from this fixed-camera diagnostic training; no optimization',
            'rows': rows,
            'mean_13_joint_mm': float(np.mean([r['response']['correct']['mean_13_joint_mm'] for r in rows])),
            'mean_swap_change_mm': float(np.mean([r['response']['image_swap_output_change_mm'] for r in rows])),
            'per_pose_mean_13_joint_mm': np.mean([r['response']['correct']['per_pose_13_joint_mm'] for r in rows], axis=0).tolist()}
atomic_json(run / 'transfer_check.json', transfer)

verified = []
for pose in selection['pose_ids']:
    case = run / 'public' / pose / 'input'
    (case / 'images').mkdir(parents=True, exist_ok=False)
    for camera in selection['camera_ids']:
        shutil.copy2(data.image_path(pose, camera), case / 'images' / f'{camera}.png')
    atomic_json(case / 'cameras.json', [data.records[c] for c in selection['camera_ids']])
    destination = case.parent / 'prediction'
    subprocess.run([sys.executable, '-B', '-m', 'azimuth.training.pose_train', 'predict',
                    '--project', str(project), '--case', str(case), '--weights', str(run / 'rgb/weights.pt'),
                    '--output', str(destination)], env=os.environ.copy(), check=True)
    with np.load(destination / 'mesh.npz') as actual, np.load(run / 'predictions' / pose / 'mesh.npz') as expected:
        delta = float(np.linalg.norm(actual['vertices'] - expected['vertices'], axis=-1).max())
        assert delta <= 1e-5 and np.array_equal(actual['faces'], expected['faces'])
    verified.append({'pose_id': pose, 'max_vertex_difference_m': delta, 'face_topology_exact': True})
atomic_json(run / 'public_prediction_verification.json', {
    'weights_sha256': sha256((run / 'rgb/weights.pt').read_bytes()).hexdigest(),
    'inputs': 'three RGB frames and calibration; no pose labels in the public input directories', 'cases': verified})
print(json.dumps({'transfer_mean_mm': transfer['mean_13_joint_mm'], 'public_prediction_cases': verified}))
