"""Check and assemble separately authored independent pose references."""
import argparse
from hashlib import sha256
from pathlib import Path
import shutil

import numpy as np
import torch

from azimuth.body import BodyModel, load_pose
from azimuth.case import read_json
from azimuth.collision import assess_mesh
from azimuth.training.pose_train import EVAL_JOINTS
from azimuth.training.train_views import atomic_json


def checksum(path):
    return sha256(path.read_bytes()).hexdigest()


def is_contact(gap):
    return gap is not None and -.1 <= gap <= 5.


@torch.no_grad()
def assemble(project, stage):
    torch.set_num_threads(4)
    mesh_model = BodyModel(project/'model/smplx/SMPLX_NEUTRAL.npz')
    chair = read_json(project/'model/chair.json')
    manifest = read_json(project/'data/training/multiview_poses_v1/manifest.json')
    previous = {}
    for name, item in manifest['pose_files'].items():
        q,t = load_pose(project/item['label'])
        _, joints = mesh_model(torch.from_numpy(q),torch.from_numpy(t),mesh=False)
        previous[name] = joints.numpy()[EVAL_JOINTS]
    ids = [f'{family}_{index:02}' for family in ('ground','reach','raised') for index in range(1,5)]
    report = []
    for name in ids:
        family = name.split('_')[0]
        source = stage/('raised' if family == 'raised' else 'ground_reach')/name
        target = stage/'cases'/name/'reference'
        source_dependencies = [source/item for item in ('pose.npz','mesh.npz','quality.json')]
        if not all(p.is_file() for p in source_dependencies):
            raise FileNotFoundError(f'Reference not ready for {name}')
        q,t = load_pose(source/'pose.npz')
        v,joints = mesh_model(torch.from_numpy(q),torch.from_numpy(t))
        with np.load(source/'mesh.npz',allow_pickle=False) as stored:
            if (not np.allclose(stored['vertices'],v.numpy(),atol=2e-6,rtol=0)
                    or not np.array_equal(stored['faces'],mesh_model.faces)):
                raise ValueError(f'Reference model and mesh disagree for {name}')
        score = assess_mesh(v.numpy(),mesh_model.faces,chair,mesh_model.template)
        if (score['ground_penetration_mm'] > .1 or any(score['intersecting_triangles_by_component'].values())
                or score['components_enclosed_by_human_mesh']):
            raise ValueError(f'Reference collides with floor/chair in {name}')
        if not any(is_contact(gap) for gap in score['seat_gap_mm'].values()):
            raise ValueError(f'Reference has no seat contact in {name}')
        minima = {side:min(regions.values()) for side,regions in score['feet_gap_mm'].items()}
        raised = [side for side,gap in minima.items() if gap >= 15.]
        planted = [side for side,gap in minima.items() if is_contact(gap)]
        if (family == 'raised' and (len(raised) != 1 or len(planted) != 1)
                or family != 'raised' and (raised or len(planted) != 2)):
            raise ValueError(f'Failed reference foot contact design in {name}: {minima}')
        distances = {key:1000*float(np.linalg.norm(joints.numpy()[EVAL_JOINTS]-value,axis=-1).mean())
                     for key,value in previous.items()}
        neighbor = min(distances,key=distances.get)
        if distances[neighbor] < 1.:
            raise ValueError(f'Reference repeats an earlier pose: {name}')
        target.mkdir(parents=True,exist_ok=False)
        shutil.copy2(source/'pose.npz',target/'pose.npz')
        np.savez_compressed(target/'mesh.npz',vertices=v.numpy(),faces=mesh_model.faces,joints_m=joints.numpy())
        row = {'id':name,'family':family,'raised_side':raised[0] if raised else None,
               'contacting_feet':planted,'reference_lift_min_mm':minima[raised[0]] if raised else None,
               'closest_existing_pose':neighbor,'closest_existing_pose_13_joint_mm':distances[neighbor],
               'geometry':score,'authored_controls':read_json(source/'quality.json')}
        atomic_json(target/'quality.json',row)
        report.append(row)
        print(name, 'reference geometry accepted', minima, 'nearest prior', distances[neighbor], flush=True)
    atomic_json(stage/'pose_ids.json',ids)
    atomic_json(stage/'reference_checks.json',{'complete':True,'poses':report})


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project',type=Path,required=True)
    parser.add_argument('--stage',type=Path,required=True)
    args=parser.parse_args()
    assemble(args.project,args.stage)
