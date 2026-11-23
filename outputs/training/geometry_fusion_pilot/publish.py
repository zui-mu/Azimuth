"""Copy verified pilot code and results into the Azimuth project."""

import hashlib
import json
from pathlib import Path
import shutil

import numpy as np


stage = Path(__file__).resolve().parent
project = Path('E:/Coding/personal/Azimuth')
destination = project / 'outputs/training/geometry_fusion_pilot'
results = stage / 'results'
modules = ('geometry_pilot.py', 'geometry_pose_net.py', 'geometry_labels.py')
tests = ('test_geometry_pilot.py', 'test_geometry_pose_net.py', 'test_geometry_labels.py')
dig = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
load = lambda path: json.loads(path.read_text(encoding='utf-8'))

assert not destination.exists()
for name in (*modules, *tests):
    folder = 'azimuth/training' if name in modules else 'tests'
    assert not (project / 'code' / folder / name).exists(), name
plan_sha = dig(stage / 'pilot_protocol.json')
assert plan_sha == '19cd1c7bc37bd321d27ee1419598344364ed3471d4d858fdb5223f72e40bfa99'
for phase in ('fixed', 'development'):
    for variant in ('baseline', 'geometry'):
        folder = results / phase / variant
        report = load(folder / 'report.json')
        assert report['complete'] and report['completed_steps'] == 300
        assert report['identity']['protocol_sha256'] == plan_sha
        assert report['identity']['files'] == {name: dig(stage / name) for name in modules}
        assert (folder / 'weights.pt').stat().st_size > 0

demo = results / 'demo'
proof = load(demo / 'blender_verification.json')
assert len(proof) == 3 and all(row['max_vertex_difference_m'] == 0 and row['chair_preserved'] for row in proof)
public = {}
for variant in ('baseline', 'geometry'):
    with np.load(demo / variant / 'mesh.npz', allow_pickle=False) as batch, \
            np.load(demo / f'independent-{variant}' / 'mesh.npz', allow_pickle=False) as cli:
        delta = float(np.linalg.norm(batch['vertices'] - cli['vertices'], axis=-1).max())
        assert delta < 1e-5 and np.array_equal(batch['faces'], cli['faces'])
        public[variant] = {'max_vertex_delta_m':delta, 'topology_exact':True}
(demo / 'public_verification.json').write_text(json.dumps(public, indent=2) + '\n', encoding='utf-8')
assert (demo / 'comparison.png').stat().st_size > 0
assert (results / 'geometry_residual_audit.json').is_file()
readme = project / 'README.md'
old_readme = readme.read_bytes()
heading = '## 三视角相机几何融合短训'
assert heading.encode('utf-8') not in old_readme
destination.mkdir()
shutil.copytree(results, destination / 'results')
for path in stage.iterdir():
    if path.is_file() and path.suffix in ('.py','.md','.json','.log','.ps1'):
        shutil.copy2(path, destination / path.name)
for name in (*modules, *tests):
    folder = 'azimuth/training' if name in modules else 'tests'
    installed = project / 'code' / folder / name
    shutil.copy2(stage / name, installed)
    assert dig(installed) == dig(stage / name)
(destination / 'README.before-geometry-fusion.md').write_bytes(old_readme)
addition = (
    '\n\n' + heading + '\n\n'
    '在同一训练预算下比较原模型与使用热图和标定相机进行几何融合的新模型。'
    '在 6 个留出姿态的 24 组输入上，300 步关节误差分别为 61.61 和 61.78 mm，'
    '训练均值姿态为 59.84 mm。三角化消融、完整设置和可复跑命令见'
    '[实验记录](outputs/training/geometry_fusion_pilot/report.md)。\n'
).encode('utf-8')
temporary = readme.with_name('README.geometry_fusion.tmp')
assert not temporary.exists()
temporary.write_bytes(old_readme + addition)
temporary.replace(readme)
assert readme.read_bytes() == old_readme + addition
hashes = {path.relative_to(destination).as_posix():dig(path) for path in destination.rglob('*') if path.is_file()}
for relative, sha in hashes.items():
    assert dig(destination / relative) == sha
(destination / 'artifact_hashes.json').write_text(json.dumps(hashes, indent=2) + '\n', encoding='utf-8')
print(json.dumps({'path':str(destination), 'files':len(hashes), 'cli_mesh_parity':public}))
