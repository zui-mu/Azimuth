"""Exercise public inference for both selected models on the frozen camera demo."""
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import numpy as np

stage=Path(__file__).resolve().parent
project=Path('E:/Coding/personal/Azimuth')
run=stage/'results'
plan=json.loads((stage/'camera_plan.json').read_text())
assert (run/'evaluation.json').is_file()
pose=plan['demo']['pose_id'];cameras=plan['demo']['camera_ids']
dataset=project/'data/training/multiview_poses_v1'
table={r['id']:r for r in json.loads((dataset/'cameras.json').read_text())}
case=run/'demo/input'
(case/'images').mkdir(parents=True,exist_ok=False)
for camera in cameras:shutil.copy2(dataset/'views'/pose/f'{camera}.png',case/'images'/f'{camera}.png')
(case/'cameras.json').write_text(json.dumps([table[c] for c in cameras],indent=2)+'\n')
rows=[]
for variant in ('curriculum','direct'):
    weights=run/variant/'weights.pt';output=run/'demo'/variant
    subprocess.run([sys.executable,'-B','-m','azimuth.training.pose_train','predict','--project',str(project),
                    '--case',str(case),'--weights',str(weights),'--output',str(output)],check=True,env=os.environ.copy())
    with np.load(output/'mesh.npz') as a,np.load(run/variant/'predictions'/pose/'mesh.npz') as b:
        difference=float(np.linalg.norm(a['vertices']-b['vertices'],axis=-1).max())
        assert difference<=1e-5 and np.array_equal(a['faces'],b['faces'])
    rows.append({'variant':variant,'max_vertex_difference_m':difference,'face_topology_exact':True,
                 'weights_sha256':sha256(weights.read_bytes()).hexdigest()})
(run/'demo/public_verification.json').write_text(json.dumps({'pose_id':pose,'camera_ids':cameras,'models':rows,
    'inputs':'three photos and calibration; no reference pose in inference input'},indent=2)+'\n')
print(json.dumps(rows))
