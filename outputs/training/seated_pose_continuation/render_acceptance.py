"""Render the frozen acceptance cases with an independent three-camera rig."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(HERE.with_name('direct_arm_pose_study')))
import render_direct_arm as renderer

def rows_for_phase(phase):
    path = HERE/'references/examples.json'
    rows = sorted(renderer.base.read_json(path)['examples'],key=lambda row:row['id'])
    families = sorted({row['family'] for row in rows})
    if len(rows)!=24 or len(families)!=4 or any(row['split']!='acceptance' for row in rows):
        raise ValueError('Expected 24 independent poses')
    return path,rows,families

renderer.STUDY = HERE
renderer.PHASES['acceptance'] = ('acceptance','holdout','examples.json',4)
renderer.CAMERAS['acceptance'] = ((-58.,13.,2.77,30.,.5),(-6.,18.,2.90,30.5,-.5),(53.,25.,2.83,31.,.4))
renderer.scene_tools.PALETTES['acceptance'] = (
    ((.50,.34,.25),(.23,.32,.38),(.44,.25,.26),(.41,.48,.35),(.55,.61,.64)),
    ((.38,.24,.17),(.26,.37,.27),(.34,.27,.39),(.50,.40,.32),(.62,.56,.48)),
    ((.60,.42,.31),(.38,.30,.23),(.19,.35,.41),(.36,.42,.50),(.57,.55,.58)),
    ((.33,.22,.16),(.35,.23,.38),(.33,.44,.25),(.56,.48,.35),(.66,.65,.52)),
)
renderer.rows_for_phase = rows_for_phase
renderer.render('acceptance',('plain','varied'),False)
