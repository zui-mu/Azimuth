"""Publish verified diagnostic artifacts without replacing any historical run."""
from hashlib import sha256
import json
from pathlib import Path
import shutil

stage = Path(__file__).resolve().parent
project = Path('E:/Coding/personal/Azimuth')
destination = project / 'outputs/training/image_learning_diagnostic'
load = lambda path: json.loads(path.read_text(encoding='utf-8'))
probe = load(stage / 'checkpoint_probe/checkpoint_probe.json')
for path, expected in probe['source_files'].items():
    assert sha256(Path(path).read_bytes()).hexdigest() == expected
summary = load(stage / 'fixed_camera/summary.json')
assert summary['runs']['rgb']['completed_steps'] == summary['runs']['camera_only']['completed_steps'] == 300
assert summary['runs']['rgb']['last_metrics']['passes_memorization_gate']
public = load(stage / 'fixed_camera/public_prediction_verification.json')
assert len(public['cases']) == 6 and all(r['max_vertex_difference_m'] <= 1e-5 and r['face_topology_exact'] for r in public['cases'])
blender = load(stage / 'fixed_camera/blender_verification.json')
assert len(blender) == 6 and all(r['max_vertex_difference_m'] == 0 and r['chair_preserved'] for r in blender)
tests = (stage / 'installed_tests.log').read_text(encoding='utf-8-sig')
assert 'Ran 72 tests' in tests and '\nOK' in tests
for name in ('comparison_1.png', 'comparison_2.png'):
    assert (stage / 'fixed_camera' / name).is_file()
appendix = (stage / 'readme_append.md').read_text(encoding='utf-8')
readme = project / 'README.md'
original = readme.read_bytes()
assert appendix.splitlines()[0] not in original.decode('utf-8-sig')
destination.mkdir(exist_ok=False)
for name in ('checkpoint_probe', 'fixed_camera'):
    shutil.copytree(stage / name, destination / name)
for name in ('selection.json', 'contact_sheet.png', 'design.md', 'plan.md',
             'review.md', 'review_resolution.md', 'installed_tests.log', 'fixed_train.log',
             'probe.log', 'transfer_public.log', 'blender_review.log',
             'transfer_and_predict.py', 'render_fixed_review.py'):
    shutil.copy2(stage / name, destination / name)
shutil.copy2(readme, destination / 'README.before-diagnostic.md')
readme.write_bytes(original + b'\n\n' + appendix.encode('utf-8') + b'\n')
assert readme.read_bytes().startswith(original)
transfer = load(stage / 'fixed_camera/transfer_check.json')
overall = {'date': '2026-11-15', 'status': 'complete',
           'historical_checkpoint_probe_complete': True,
           'fixed_camera_memorization_passed': True,
           'sampled_new_camera_generalization_passed': False,
           'fixed_rgb_mean_13_joint_mm': summary['runs']['rgb']['last_metrics']['correct']['mean_13_joint_mm'],
           'fixed_zeroimage_last300_mean_13_joint_mm': summary['runs']['camera_only']['last_metrics']['correct']['mean_13_joint_mm'],
           'same_poses_new_camera_mean_13_joint_mm': transfer['mean_13_joint_mm'],
           'geometry_fusion_architecture_implemented': False,
           'mesh_contact_training_implemented': False,
           'next': 'Keep six poses/settings fixed, gradually add cameras with held-out camera checks; isolate augmentation and LR effects afterward.',
           'limitations': ['Training-input memorization only', 'No new-action or real-photo accuracy claim',
                           'No guarantee of collision-free reconstruction on new inputs',
                           'Multiple factors changed in the small diagnostic; no isolated cause of the earlier failure established']}
(destination / 'summary.json').write_text(json.dumps(overall, indent=2) + '\n', encoding='utf-8')
paths = [destination / 'selection.json', destination / 'summary.json',
         destination / 'checkpoint_probe/checkpoint_probe.json', destination / 'fixed_camera/protocol.json',
         destination / 'fixed_camera/summary.json', destination / 'fixed_camera/transfer_check.json',
         project / 'code/azimuth/training/image_diagnostic.py', project / 'code/tests/test_image_diagnostic.py', readme]
paths.extend(destination / f'fixed_camera/{name}/{which}' for name in ('rgb', 'camera_only')
             for which in ('weights.pt', 'last_weights.pt'))
inventory = {p.relative_to(project).as_posix(): sha256(p.read_bytes()).hexdigest() for p in paths}
(destination / 'artifact_hashes.json').write_text(json.dumps(inventory, indent=2) + '\n', encoding='utf-8')
print(json.dumps({'published': str(destination), 'source_checkpoints_unchanged': True,
                  'readme_append_only': True, 'hashes': len(inventory)}))
