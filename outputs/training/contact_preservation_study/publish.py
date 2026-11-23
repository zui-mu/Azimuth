"""Archive verified Azimuth contact preservation training and inference."""
from hashlib import sha256
import json
from pathlib import Path
import shutil

import numpy as np


stage = Path(__file__).resolve().parent
project = Path('E:/Coding/personal/Azimuth')
destination = project/'outputs/training/contact_preservation_study'
results = stage/'results'
modules = ('contact_optimization.py','contact_corrector.py','hip_contact_optimization.py',
           'hip_contact_corrector.py','predict_hip_contact.py')
tests = ('test_contact_corrector.py','test_hip_contact_corrector.py')
installed = {name:project/'code/azimuth/training'/name for name in modules}
installed.update({name:project/'code/tests'/name for name in tests})
digest = lambda p: sha256(p.read_bytes()).hexdigest()
load = lambda p: json.loads(p.read_text(encoding='utf-8'))
assert not destination.exists() and not any(p.exists() for p in installed.values())
evaluation = load(results/'evaluation.json')
additional = load(results/'hip_clearance/evaluation.json')
assert evaluation['complete'] and additional['complete'] and additional['validation']['passed']
assert evaluation['steps_per_variant'] == additional['identity']['steps'] == 600
assert {key:additional['identity'][key] for key in ('trainer_sha256','corrector_sha256','fresh_sha256')} == {
       'trainer_sha256':digest(stage/'contact_optimization.py'), 'corrector_sha256':digest(stage/'contact_corrector.py'),
       'fresh_sha256':digest(stage/'fresh_camera_plan.json')}
assert additional['identity']['extra_trainer_sha256'] == digest(stage/'hip_contact_optimization.py')
assert additional['identity']['hip_corrector_sha256'] == digest(stage/'hip_contact_corrector.py')
assert all(load(results/name/'curve.json')[-1]['step'] == 600 for name in ('bounded_pose','bounded_contact','hip_clearance'))
for key, expected, floor in (('regression',24,1),('new_cameras',12,0)):
    row = additional['assessment'][key]['model']
    geometry = row['geometry']['summary']
    assert geometry['cases'] == expected
    assert geometry['ground_penetration_cases_over_0_1_mm'] == floor
    assert row['preservation']['max_arm_joint_displacement_mm'] == 0.
    assert row['preservation']['fixed_parameters_exact'] and row['preservation']['translation_exact']

demo = results/'demo'
proof = load(demo/'blender_verification.json')
assert len(proof) == 5 and all(row['chair_preserved'] and row['max_vertex_difference_m'] == 0 for row in proof)
with np.load(results/'hip_clearance/demo/mesh.npz',allow_pickle=False) as expected, \
        np.load(demo/'independent-hip-clearance/mesh.npz',allow_pickle=False) as actual:
    delta = float(np.linalg.norm(expected['vertices']-actual['vertices'],axis=1).max())
    assert delta < 1e-5 and np.array_equal(expected['faces'],actual['faces'])
assert (demo/'comparison.png').stat().st_size > 0 and (stage/'report.md').stat().st_size > 0
(demo/'public_verification.json').write_text(json.dumps({'max_vertex_delta_m':delta,'face_topology_exact':True})+'\n')

readme = project/'README.md'
previous = readme.read_bytes()
heading = '## 保留姿态的局部接触优化'
assert heading.encode('utf-8') not in previous
temporary = readme.with_name('README.contact_preservation.tmp')
assert not temporary.exists()
destination.mkdir()
shutil.copytree(results,destination/'results')
for path in stage.iterdir():
    if path.is_file() and path.suffix in ('.py','.ps1','.md','.json','.log'):
        shutil.copy2(path,destination/path.name)
for name,target in installed.items():
    shutil.copy2(stage/name,target)
    assert digest(target) == digest(stage/name)
(destination/'README.before-contact-preservation.md').write_bytes(previous)
addition = ('\n\n'+heading+'\n\n'
            '冻结第 4 步模型，训练小幅下肢修正。加入髋部与地面裕度后，超过 0.1 mm 的穿地'
            '在旧机位由 15/24 减至 1/24，在额外机位由 8/12 减至 0/12，肩肘腕坐标一致。'
            '[报告、结果和复跑入口](outputs/training/contact_preservation_study/report.md)。\n').encode('utf-8')
temporary.write_bytes(previous+addition)
temporary.replace(readme)
assert readme.read_bytes() == previous+addition
files = {file.relative_to(destination).as_posix():digest(file) for file in destination.rglob('*') if file.is_file()}
(destination/'artifact_hashes.json').write_text(json.dumps(files,indent=2)+'\n',encoding='utf-8')
print(json.dumps({'destination':str(destination),'archive_files':len(files),'public_mesh_delta_m':delta}))
