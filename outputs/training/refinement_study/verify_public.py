from pathlib import Path
from hashlib import sha256
import json
import numpy as np
stage=Path(__file__).resolve().parent
with np.load(stage/'results/public_prediction/mesh.npz') as public, np.load(stage/'results/assessment/seated_016__00/raw/mesh.npz') as batch:
    difference=float(np.linalg.norm(public['vertices']-batch['vertices'],axis=1).max())
    assert difference<=1e-5 and np.array_equal(public['faces'],batch['faces'])
record={'public_prediction_max_vertex_difference_m':difference,'face_topology_exact':True,
        'input':'three photos and known camera calibration; no reference pose',
        'weights_sha256':sha256(Path('E:/Coding/personal/Azimuth/outputs/training/camera_expansion_study/results/direct/weights.pt').read_bytes()).hexdigest()}
(stage/'results/public_verification.json').write_text(json.dumps(record,indent=2)+'\n')
print(json.dumps(record))
