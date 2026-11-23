"""Verify and copy the standalone landmark study to the Azimuth project."""

from hashlib import sha256
import json
from pathlib import Path
import shutil

import numpy as np


stage = Path(__file__).resolve().parent
project = Path('E:/Coding/personal/Azimuth')
destination = project / 'outputs/training/upper_body_landmark_study'
results = stage / 'results'
modules = ('upper_body_study.py', 'upper_body_net.py', 'upper_body_metrics.py')
tests = ('test_upper_body_net.py', 'test_upper_body_metrics.py')
installed = {name: project / 'code/azimuth/training' / name for name in modules}
installed.update({name: project / 'code/tests' / name for name in tests})
load = lambda path: json.loads(path.read_text(encoding='utf-8'))
digest = lambda path: sha256(path.read_bytes()).hexdigest()

assert not destination.exists() and not any(path.exists() for path in installed.values())
evaluation = load(results / 'evaluation.json')
assert evaluation['complete'] and evaluation['steps'] == 1200
assert evaluation['training_examples'] == 1152 and evaluation['validation_examples'] == 72
assert evaluation['identity']['source_sha256'] == {name: digest(stage / name) for name in modules}
prior_plan = project / 'outputs/training/geometry_fusion_pilot/pilot_protocol.json'
assert evaluation['identity']['plan_sha256'] == digest(prior_plan)
assert evaluation['two_dimensional']['count'] == 357 and evaluation['three_dimensional']['eligible_count'] == 140
assert (results / 'landmark_comparison.png').stat().st_size > 0
prediction = load(results / 'public_prediction.json')
with np.load(results / 'predictions.npz', allow_pickle=False) as data:
    pose = list(data['pose_ids']).index('pilot_009')
    camera = list(data['camera_ids']).index('view_078')
    prediction_xy = [prediction['points'][name]['normalized_xy'] for name in data['joints_names']]
    prediction_conf = [prediction['points'][name]['visibility_probability'] for name in data['joints_names']]
    delta = float(np.max(np.abs(data['predicted'][pose, camera] - prediction_xy)))
    confidence_delta = float(np.max(np.abs(data['confidence'][pose, camera] - prediction_conf)))
    assert delta < 1e-5 and confidence_delta < 1e-5
    print(json.dumps({'single_image_max_xy_delta':delta, 'confidence_delta':confidence_delta}))
assert (results / 'weights.pt').stat().st_size > 0
assert (stage / 'prior_geometry_arm_metrics.json').is_file()

readme = project / 'README.md'
previous = readme.read_bytes()
heading = '## 单图上肢定位与三角化核验'
assert heading.encode('utf-8') not in previous
temporary = readme.with_name('README.upper_body.tmp')
assert not temporary.exists()
destination.mkdir()
shutil.copytree(results, destination / 'results')
for path in stage.iterdir():
    if path.is_file() and path.suffix in ('.py','.md','.json','.log','.ps1'):
        shutil.copy2(path, destination / path.name)
shutil.copy2(prior_plan, destination / 'pilot_protocol.json')
for name, target in installed.items():
    shutil.copy2(stage / name, target)
    assert digest(target) == digest(stage / name)
(destination / 'README.before-landmark-study.md').write_bytes(previous)
addition = ('\n\n' + heading + '\n\n'
            '用 1,152 张图单独训练肩、肘、腕定位。在 72 张留出图中两腕优于均值投影，'
            '六点总体误差 7.72 px，均值投影为 5.42 px。三角化误差为 130.99 mm，'
            '均值姿态为 106.70 mm。[实验与复跑命令](outputs/training/upper_body_landmark_study/report.md)。\n')
temporary.write_bytes(previous + addition.encode('utf-8'))
temporary.replace(readme)
assert readme.read_bytes() == previous + addition.encode('utf-8')
hashes = {path.relative_to(destination).as_posix():digest(path) for path in destination.rglob('*') if path.is_file()}
(destination / 'artifact_hashes.json').write_text(json.dumps(hashes, indent=2) + '\n', encoding='utf-8')
print(json.dumps({'destination':str(destination), 'archive_files':len(hashes)}))
