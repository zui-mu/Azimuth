"""Render all whole-body reference actions through the audited scene renderer."""
from pathlib import Path
import sys
S=Path(__file__).resolve().parent
sys.dont_write_bytecode=True
sys.path.insert(0,str(S.with_name('direct_arm_pose_study')))
import render_direct_arm as r
r.STUDY=S
r.ACTIONS={'base','left','right','reach','lean','combined'}
r.PHASES={'train':('train','train','examples_train.json',16),'val':('val','val','examples_dev.json',4),'test':('test','holdout','examples.json',8)}
r.CAMERAS['val']=((-54.,15.,2.85,31.,.4),(2.,21.,2.88,30.,-.4),(56.,12.,2.80,31.,.2))
r.CAMERAS['test']=((-63.,18.,2.90,30.5,-.5),(8.,11.,2.81,30.,.5),(61.,23.,2.88,31.,-.2))
def rows_for(phase):
    split,_,name,count=r.PHASES[phase]
    path=S/'references'/name
    rows=sorted((x for x in r.base.read_json(path)['examples'] if x['split']==split),key=lambda x:x['id'])
    assert len(rows)==count*6
    return path,rows,sorted({x['family'] for x in rows})
r.rows_for_phase=rows_for
phases=sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else ['train','val','test']
for phase in phases:r.render(phase,r.APPEARANCES,False)
