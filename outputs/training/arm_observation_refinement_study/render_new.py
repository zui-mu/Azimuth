"""Render newly sampled families with existing paired calibrated capture code."""
import sys
from pathlib import Path
S=Path(__file__).resolve().parent
sys.dont_write_bytecode=True
sys.path.insert(0,str(S.with_name('direct_arm_pose_study')))
import render_direct_arm as render
render.STUDY=S
render.PHASES={'train':('train','train','examples_train.json',8),'val':('val','val','examples_dev.json',4),'test':('test','holdout','examples.json',8)}
render.CAMERAS['val']=((-53.,16.,2.83,31.,.7),(3.,20.,2.87,30.5,-.7),(55.,12.,2.81,30.5,.4))
render.CAMERAS['test']=((-60.,19.,2.91,30.5,-.6),(9.,12.,2.80,30.,.6),(60.,22.,2.89,30.5,-.2))
original=render.rows_for_phase
def rows(phase):
    split,_,name,count=render.PHASES[phase]
    manifest=S/'references'/name
    cases=sorted((r for r in render.base.read_json(manifest)['examples'] if r['split']==split and r['id'].startswith('newarm_')),key=lambda r:r['id'])
    if len(cases)!=count*5: raise ValueError('Unexpected new-family count')
    return manifest,cases,sorted({r['family'] for r in cases})
render.rows_for_phase=rows
phases = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else ['train','val','test']
for phase in phases:
    if phase not in render.PHASES:
        raise ValueError(f'Unknown capture phase {phase}')
    render.render(phase,render.APPEARANCES,False)
