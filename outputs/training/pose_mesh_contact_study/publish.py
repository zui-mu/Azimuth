"""Verify and archive the completed Azimuth phase 4 and phase 5 training."""
from hashlib import sha256
import json
from pathlib import Path
import shutil

import numpy as np


stage = Path(__file__).resolve().parent
project = Path('E:/Coding/personal/Azimuth')
destination = project / 'outputs/training/pose_mesh_contact_study'
results = stage / 'results'
modules = ('phase45_study.py', 'arm_pose_fusion.py', 'mesh_training.py', 'phase45_eval.py')
tests = ('test_arm_pose_fusion.py', 'test_mesh_training.py', 'test_phase45_eval.py')
installed = {name: project / 'code/azimuth/training' / name for name in modules}
installed.update({name: project / 'code/tests' / name for name in tests})
load = lambda path: json.loads(path.read_text(encoding='utf-8'))
digest = lambda path: sha256(path.read_bytes()).hexdigest()

assert not destination.exists() and not any(path.exists() for path in installed.values())
evaluation = load(results / 'evaluation.json')
gate = load(results / 'stage4_gate.json')
assert evaluation['complete'] and gate['passed'] and evaluation['stage4_gate'] == gate
assert evaluation['identity']['code_sha256'] == {name: digest(stage / name) for name in modules}
assert evaluation['identity']['assessment_sha256'] == digest(stage / 'assessment_plan.json')
assert gate['source_sha256'] == digest(results / 'stage4/selected.pt')
assert load(results/'stage4/curve.json')[-1]['step'] == 1800
for name, record in evaluation['variants'].items():
    curve = load(results / name / 'curve.json')
    assert curve[-1]['step'] == (1800 if name == 'stage4' else 600)
    weights = results / name / ('selected.pt' if name == 'stage4' else 'weights.pt')
    assert record['source_weights_sha256'] == digest(weights)
    assert record['geometry']['summary']['cases'] == 24
    assert record['pose']['aggregate']['sample_count'] == 24
    if name != 'stage4':
        assert curve[0]['validation'] == gate['validation'] or curve[0]['validation']['aggregate'] == gate['validation']

demo = results / 'demo'
proof = load(demo / 'blender_verification.json')
assert len(proof) == 5 and all(r['chair_preserved'] and r['max_vertex_difference_m'] == 0 for r in proof)
assert (demo / 'comparison.png').stat().st_size > 0
with np.load(demo / 'mesh_contact/mesh.npz', allow_pickle=False) as batch, \
        np.load(demo / 'independent-contact/mesh.npz', allow_pickle=False) as independent:
    error = float(np.linalg.norm(batch['vertices'] - independent['vertices'], axis=-1).max())
    assert error < 1e-5 and np.array_equal(batch['faces'], independent['faces'])
(demo / 'public_verification.json').write_text(json.dumps({'max_vertex_delta_m':error, 'face_topology_exact':True}) + '\n')

readme = project / 'README.md'
previous = readme.read_bytes()
heading = '## 三视角姿态融合与网格接触训练'
assert heading.encode('utf-8') not in previous
temporary = readme.with_name('README.phase45.tmp')
assert not temporary.exists()
destination.mkdir()
shutil.copytree(results, destination / 'results')
for path in stage.iterdir():
    if path.is_file() and path.suffix in ('.py','.md','.json','.log','.ps1'):
        shutil.copy2(path, destination / path.name)
for name, target in installed.items():
    shutil.copy2(stage / name, target)
    assert digest(target) == digest(stage / name)
(destination / 'README.before-phase45.md').write_bytes(previous)
addition = ('\n\n' + heading + '\n\n'
            '冻结上肢定位器后训练相机几何与 SMPL-X 参数回归，第 4 步开发误差为 35.12 mm。'
            '第 5 步从同一权重各继续训练 600 步，接触组穿地为 4/24，姿态组为 16/24。'
            '[报告、权重与复跑入口](outputs/training/pose_mesh_contact_study/report.md)。\n')
temporary.write_bytes(previous + addition.encode('utf-8'))
temporary.replace(readme)
assert readme.read_bytes() == previous + addition.encode('utf-8')
hashes = {path.relative_to(destination).as_posix():digest(path) for path in destination.rglob('*') if path.is_file()}
(destination / 'artifact_hashes.json').write_text(json.dumps(hashes, indent=2) + '\n', encoding='utf-8')
print(json.dumps({'destination':str(destination), 'archive_files':len(hashes), 'public_delta_m':error}))
