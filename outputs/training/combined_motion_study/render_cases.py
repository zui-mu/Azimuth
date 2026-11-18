"""Batch render matched training and independent development/test triplets."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0,str(HERE.with_name('direct_arm_pose_study')))
import render_direct_arm as renderer

COUNTS = {'expanded':18,'devel':4,'blind':6}


def rows_for_phase(phase):
    path = HERE/'references'/f'{phase}.json'
    rows = sorted(renderer.base.read_json(path)['examples'],key=lambda row:row['id'])
    families = sorted({row['family'] for row in rows})
    if len(rows)!=6*COUNTS[phase] or len(families)!=COUNTS[phase]:
        raise ValueError(f'Unexpected {phase} pose count')
    return path,rows,families


renderer.STUDY = HERE
renderer.CAMERAS.update(expanded=renderer.CAMERAS['train'],
    devel=((-52.,14.,2.87,31.,-.6),(5.,19.,2.88,30.5,.35),(64.,10.,2.77,30.5,.6)),
    blind=((-66.,11.,2.94,31.,.8),(-3.,24.,2.90,30.,-.8),(48.,16.,2.81,30.5,.2)))
for phase, source in (('expanded','train'),('devel','val'),('blind','test')):
    renderer.PHASES[phase] = (phase,'train' if phase=='expanded' else 'holdout',f'{phase}.json',COUNTS[phase])
    renderer.scene_tools.PALETTES[phase] = renderer.scene_tools.PALETTES[source]
renderer.rows_for_phase = rows_for_phase

phases = sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else COUNTS
for phase in phases:
    renderer.render(phase,renderer.APPEARANCES,False)
