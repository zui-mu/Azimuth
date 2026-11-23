"""Publish verified study additively; preserve prior README bytes and experiments."""
from pathlib import Path
from hashlib import sha256
import json
import shutil

stage=Path(__file__).resolve().parent
project=Path('E:/Coding/personal/Azimuth')
target=project/'outputs/training/refinement_study'
load=lambda p:json.loads(p.read_text(encoding='utf-8'))
digest=lambda p:sha256(p.read_bytes()).hexdigest()
assert not target.exists(), 'Refuse to overwrite an existing study'
assert digest(stage/'camera_plan.json')=='38f0d5f2094d1cf66c73883f0d060328f4c8c77c7e8ea5d65e367768ad6daf25'
identity=load(stage/'results/identity.json')
assert identity['module_sha256']==digest(stage/'refinement_study.py')
assert digest(stage/'refinement_study.py')==digest(project/'code/azimuth/training/refinement_study.py')
assert digest(stage/'test_refinement_study.py')==digest(project/'code/tests/test_refinement_study.py')
assert 'Ran 90 tests' in (stage/'installed_tests.log').read_text()
assert (stage/'installed_tests.log').read_text().strip().endswith('OK')
assert load(stage/'results/public_verification.json')['public_prediction_max_vertex_difference_m']==0
proof=load(stage/'results/demo/blender_verification.json')
assert len(proof)==5 and all(p['max_vertex_difference_m']==0 and p['chair_preserved'] for p in proof)
for name in ('comparison.png','raw.blend','contact.blend'):
    assert (stage/'results/demo'/name).stat().st_size>0
assert (stage/'results/assessment_comparison.png').stat().st_size>0
assert (stage/'final_result_audit.md').is_file()
audit=load(stage/'audit_result.json')
assert audit['passed'] is True, 'Independent artifact audit must pass'
plan=load(stage/'camera_plan.json')
source_hashes={row['path']:row['sha256'] for row in plan['provenance']['source_files'].values()}
source_hashes.update(plan['provenance']['pose_label_hashes'])
source_hashes.update(plan['provenance']['geometry_source_hashes'])
source_hashes.update(plan['provenance']['image_sha256'])
source_hashes.update(identity['source_code_sha256'])
for relative,expected in source_hashes.items():
    assert digest(project/relative)==expected,relative
for role,count in (('validation',24),('assessment',48),('regression',12)):
    report=load(stage/'results'/role/'summary.json')
    assert report['complete'] and report['case_count']==count and report['identity']==identity
    for case in report['cases']:
        for relative,expected in case['artifact_hashes'].items():
            assert digest(stage/'results'/role/case['case_id']/relative)==expected
readme=project/'README.md';before=readme.read_bytes();addition=(stage/'readme_append.md').read_bytes()
assert addition.splitlines()[0] not in before
target.mkdir(parents=True)
shutil.copytree(stage/'results',target/'results')
shutil.copytree(stage/'results_pre_audit',target/'results_pre_audit')
for p in stage.iterdir():
    if p.is_file() and p.suffix in ('.py','.ps1','.md','.json','.log','.csv','.png') and p.name!='publication.json':
        shutil.copy2(p,target/p.name)
(target/'README.before-refinement-study.md').write_bytes(before)
temporary=project/'README.refinement-study.tmp'
assert not temporary.exists()
temporary.write_bytes(before+b'\n\n'+addition)
temporary.replace(readme)
assert readme.read_bytes()==before+b'\n\n'+addition
for filename in ('plan.md','progress.md'):
    text=(stage/filename).read_text(encoding='utf-8')
    if filename=='plan.md':text=text.replace('- [ ]','- [x]')
    else:text+='\nCompleted: all84cases/336branches,90tests, independentresultaudit,publicpredictdelta0,5Blenderreopensdelta0,visualchecks,verifiedpublication. Networkweightsunchanged; rawretained; nofuturetrainingstarted.\n'
    (stage/filename).write_text(text,encoding='utf-8')
    shutil.copy2(stage/filename,target/filename)
files={str(p.relative_to(target)).replace('\\','/'):digest(p) for p in target.rglob('*') if p.is_file()}
installed={str(p.relative_to(project)).replace('\\','/'):digest(p) for p in
           (project/'code/azimuth/training/refinement_study.py',project/'code/tests/test_refinement_study.py',readme)}
manifest={'study_files':files,'project_files':installed,'source_fingerprints':source_hashes}
(target/'artifact_hashes.json').write_text(json.dumps(manifest,indent=2)+'\n')
for rel,expected in files.items():assert digest(target/rel)==expected,rel
for rel,expected in installed.items():assert digest(project/rel)==expected,rel
publication={'destination':str(target),'status':'verified','study_files_verified':len(files),
             'project_files_verified':len(installed),'unchanged_sources_verified':len(source_hashes)}
(stage/'publication.json').write_text(json.dumps(publication,indent=2)+'\n')
print(json.dumps(publication,indent=2))
