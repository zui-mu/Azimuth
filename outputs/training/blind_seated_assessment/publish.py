"""Archive the sealed independent seating assessment with verified file hashes."""

import csv
from hashlib import sha256
import json
from pathlib import Path
import shutil

import numpy as np


stage=Path(__file__).resolve().parent
project=Path('E:/Coding/personal/Azimuth')
destination=project/'outputs/training/blind_seated_assessment'
source=stage/'results'
load=lambda path:json.loads(path.read_text(encoding='utf-8'))
digest=lambda path:sha256(path.read_bytes()).hexdigest()
assert not destination.exists()
sealed=load(stage/'sealed_manifest.json')
scores=load(source/'evaluation.json')
assert scores['complete'] and scores['manifest_sha256']==digest(stage/'sealed_manifest.json')
assert scores['model_sha256']==sealed['model_sha256']
assert digest(stage/'blind_seated_eval.py')==sealed['scoring_script_sha256']
assert len(sealed['poses'])==12
for clip in sealed['poses']:
    for relative,expected in clip['input_hashes'].items():
        assert digest(stage/relative)==expected,relative
with (source/'per_case.csv').open(encoding='utf-8-sig',newline='') as stream:
    rows=list(csv.DictReader(stream))
assert len(rows)==48 and len({(r['condition'],r['model'],r['id']) for r in rows})==48
for condition in ('full','crop'):
    for model in ('base','contact'):
        score=scores['conditions'][condition][model]['aggregate']
        assert score['count']==12 and score['raised_foot_put_on_floor_count']==4
        assert score['chair_intersection_cases']==0
proof=load(source/'demo/blender_verification.json')
assert len(proof)==4 and all(r['chair_preserved'] and r['max_vertex_difference_m']==0 for r in proof)
with np.load(source/'public-demo/mesh.npz',allow_pickle=False) as actual, \
        np.load(source/'predictions/raised_01/full/contact/mesh.npz',allow_pickle=False) as expected:
    displacement=float(np.linalg.norm(actual['vertices']-expected['vertices'],axis=1).max())
    assert displacement < 1e-5 and np.array_equal(actual['faces'],expected['faces'])
(source/'public_verification.json').write_text(json.dumps({'max_vertex_difference_m':displacement,
        'face_topology_exact':True})+'\n',encoding='utf-8')
assert (source/'demo/comparison.png').stat().st_size>0 and (stage/'reference_contact_sheet.png').stat().st_size>0
readme=project/'README.md'
previous=readme.read_bytes()
heading='## 新姿态与单视角裁切的独立验收'
assert heading.encode('utf-8') not in previous
temporary=readme.with_name('README.blind_seated.tmp')
assert not temporary.exists()
destination.mkdir()
shutil.copytree(stage/'cases',destination/'cases')
shutil.copytree(source,destination/'results')
for item in stage.iterdir():
    if item.is_file() and item.suffix in ('.py','.md','.json','.png','.log'):
        shutil.copy2(item,destination/item.name)
(destination/'reference_source_audits').mkdir()
for relative in ('ground_reach/manifest.json','ground_reach/blender_triangle_audit.json','raised/manifest.json'):
    shutil.copy2(stage/relative,destination/'reference_source_audits'/relative.replace('/','_'))
(destination/'README.before-blind-seated.md').write_bytes(previous)
addition=('\n\n'+heading+'\n\n'
          '封存 12 个新坐姿与完整或单张裁切图，比较冻结姿态模型与接触优化版。接触版在这批输入上通过地面检查，'
          '但四个参考抬脚均预测到地面附近。[独立验收报告、逐例数据与场景](outputs/training/blind_seated_assessment/report.md)。\n').encode('utf-8')
temporary.write_bytes(previous+addition)
temporary.replace(readme)
assert readme.read_bytes()==previous+addition
fingerprints={file.relative_to(destination).as_posix():digest(file) for file in destination.rglob('*') if file.is_file()}
(destination/'artifact_hashes.json').write_text(json.dumps(fingerprints,indent=2)+'\n',encoding='utf-8')
print(json.dumps({'destination':str(destination),'archive_files':len(fingerprints),'public_mesh_delta_m':displacement}))
