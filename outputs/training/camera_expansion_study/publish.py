"""Archive the verified local study; preserve earlier project results."""
from pathlib import Path
import hashlib
import json
import shutil

stage = Path(__file__).resolve().parent
project = Path('E:/Coding/personal/Azimuth')
destination = project / 'outputs/training/camera_expansion_study'
results = stage / 'results'

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def read(path):
    return json.loads(path.read_text(encoding='utf-8'))

def write(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')

assert not destination.exists(), 'Refuse to replace an existing study'
plan_hash = 'cb6b2018dbc9606e566fe491d7a7b0ef99c3349c97722fd63db21cf11977183f'
assert digest(stage / 'camera_plan.json') == plan_hash
preflight = read(stage / 'preflight.json')
assert preflight['errors'] == [] and preflight['verified_hashes'] == 1161
assert preflight['image_hashes'] == 1152
selection = read(results / 'selection.json')
evaluation = read(results / 'evaluation.json')
assert selection == evaluation['selection']
assert selection['selected_run'] == 'direct'
assert selection['selected_steps'] == {'curriculum': 5200, 'direct': 4600}
source_weights = project / 'outputs/training/image_learning_diagnostic/fixed_camera/rgb/weights.pt'
training = {}
for variant in ('curriculum', 'direct'):
    report = read(results / variant / 'training.json')
    assert report['complete'] and report['completed_steps'] == 6000
    assert report['best_step'] == selection['selected_steps'][variant]
    assert report['best_validation_joint_mm'] == selection['validation_values'][variant]
    assert report['identity']['plan_sha256'] == plan_hash
    assert report['identity']['source_weights_sha256'] == digest(source_weights)
    assert digest(results / variant / 'weights.pt') == selection['weights_sha256'][variant]
    training[variant] = report
for item in read(results / 'demo/public_verification.json')['models']:
    assert item['face_topology_exact'] and item['max_vertex_difference_m'] < 1e-5
    assert item['weights_sha256'] == selection['weights_sha256'][item['variant']]
for item in read(results / 'demo/blender_verification.json'):
    assert item['chair_preserved'] and item['max_vertex_difference_m'] == 0
assert 'Ran 80 tests' in (stage / 'installed_tests.log').read_text(encoding='utf-8')
assert (stage / 'installed_tests.log').read_text(encoding='utf-8').strip().endswith('OK')
assert '1676checked conditions passed' in (stage / 'final_review.md').read_text(encoding='utf-8')
for filename in ('demo/comparison.png', 'validation_curves.png', 'demo/direct/scene.blend'):
    assert (results / filename).stat().st_size > 0
installed = {
    'module': project / 'code/azimuth/training/camera_curriculum.py',
    'tests': project / 'code/tests/test_camera_curriculum.py',
}
assert digest(installed['module']) == digest(stage / 'camera_curriculum.py')
assert digest(installed['tests']) == digest(stage / 'test_camera_curriculum.py')
readme = project / 'README.md'
original_readme = readme.read_bytes()
addition = (stage / 'readme_append.md').read_bytes()
assert addition.splitlines()[0] not in original_readme, 'README section already exists'

# Copy, then verify every result byte before appending the report.
result_hashes = {str(p.relative_to(results)).replace('\\', '/'): digest(p)
                 for p in results.rglob('*') if p.is_file()}
destination.mkdir(parents=True)
shutil.copytree(results, destination / 'results')
for relative, expected in result_hashes.items():
    assert digest(destination / 'results' / relative) == expected, relative
for path in stage.iterdir():
    if path.is_file() and path.suffix in ('.md', '.json', '.py', '.ps1', '.log', '.png'):
        shutil.copy2(path, destination / path.name)
(destination / 'README.before-camera-study.md').write_bytes(original_readme)
readme_temporary = project / 'README.camera-study.tmp'
assert not readme_temporary.exists()
readme_temporary.write_bytes(original_readme + b'\n\n' + addition)
readme_temporary.replace(readme)
assert readme.read_bytes() == original_readme + b'\n\n' + addition

completed_plan = (stage / 'plan.md').read_text(encoding='utf-8').replace('- [ ]', '- [x]')
(stage / 'plan.md').write_text(completed_plan, encoding='utf-8')
completed_progress = '''# Camera expansion study — complete

Completed 2026-11-15 under the user's authorization to continue the camera experiment.
Both runs completed 6000 additional updates from the same 300-step fixed-camera
checkpoint. Curriculum used nested 12/48/144 camera pools; direct used 144 throughout.
The frozen plan hash is cb6b2018dbc9606e566fe491d7a7b0ef99c3349c97722fd63db21cf11977183f.

Validation selected curriculum step 5200 and direct step 4600, then selected direct
between runs. The assessment was read only after selection. Mean 13-joint assessment
errors: warm baseline 63.6711 mm, curriculum 36.7867 mm, direct 29.9318 mm.
Do not replace direct step 4600 using a lower assessment result at another step.

All 80 installed tests passed. Independent audit passed 1676 conditions. The 1161
provenance hashes were rechecked before publication, including 1152 input images.
Public prediction matched batch output below 1e-5 m; Blender save/reopen had zero
vertex difference and preserved the chair. Root visually inspected the matched
comparison and validation curves. Demo direct foot penetration remains 1.657 mm;
mesh contact is not solved. Review fixes and their regressions are recorded in
review_resolution.md. No training/render process remains active.

Published to E:/Coding/personal/Azimuth/outputs/training/camera_expansion_study,
with verified copies, full checkpoints/journals, metrics, demo scenes, provenance,
and a README report. Earlier data, weights, and README contents were preserved.

Scope: six known synthetic poses, one body/chair, full-body images and known camera
calibration. This establishes only held-out-camera performance within that scope.
New actions, partial framing, real photos, other bodies/furniture, camera estimation
and contact-aware optimization remain future work. No new stage has been started.
'''
(stage / 'progress.md').write_text(completed_progress, encoding='utf-8')
for filename in ('plan.md', 'progress.md'):
    shutil.copy2(stage / filename, destination / filename)

summary = {
    'status': 'complete', 'date': '2026-11-15',
    'selected_run': 'direct', 'selected_additional_step': 4600,
    'completed_additional_steps_per_run': 6000,
    'assessment_mean_13_joint_mm': {
        'warm_baseline': evaluation['warm_baseline']['aggregate']['correct']['mean_13_joint_mm'],
        **{key: evaluation['runs'][key]['selected']['aggregate']['correct']['mean_13_joint_mm']
           for key in ('curriculum', 'direct')},
    },
    'selection_policy': 'validation only, frozen before assessment',
    'tests_passed': 80, 'independent_audit_conditions_passed': 1676,
    'provenance': preflight,
    'demo': 'results/demo/direct/scene.blend',
    'comparison': 'results/demo/comparison.png',
    'validation_curves': 'results/validation_curves.png',
    'scope': 'Six already-trained synthetic poses, one body and chair, fully framed bodies, known cameras.',
    'limitations': [
        'Not an unseen-action or real-photo evaluation.',
        'Zero-RGB is an input ablation, not a separately trained camera-only model.',
        'One seed and fixed schedules; camera count and coverage change together.',
        'No collision-free guarantee; direct demo penetrates ground by 1.657 mm.',
    ],
}
write(destination / 'summary.json', summary)
artifact_hashes = {
    'study_files': {str(p.relative_to(destination)).replace('\\', '/'): digest(p)
                    for p in destination.rglob('*') if p.is_file()},
    'project_files': {str(p.relative_to(project)).replace('\\', '/'): digest(p)
                      for p in [*installed.values(), source_weights, readme]},
}
write(destination / 'artifact_hashes.json', artifact_hashes)
for relative, expected in artifact_hashes['study_files'].items():
    assert digest(destination / relative) == expected, relative
for relative, expected in artifact_hashes['project_files'].items():
    assert digest(project / relative) == expected, relative
publication = {'destination': str(destination), 'status': 'verified',
               'copied_result_files': len(result_hashes),
               'verified_study_files': len(artifact_hashes['study_files']),
               'verified_project_files': len(artifact_hashes['project_files']),
               'summary': summary}
write(stage / 'publication.json', publication)
print(json.dumps(publication, ensure_ascii=False, indent=2))
