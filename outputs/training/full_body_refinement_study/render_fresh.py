"""Render the new poses at three novel, calibrated cameras."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(HERE.with_name('direct_arm_pose_study')))
import render_direct_arm as renderer

def rows_for_phase(phase):
    manifest = HERE / 'references/examples.json'
    rows = sorted(renderer.base.read_json(manifest)['examples'], key=lambda row: row['id'])
    families = sorted({row['family'] for row in rows})
    if len(rows) != 24 or len(families) != 4 or any(row['split'] != 'fresh' for row in rows):
        raise ValueError('Expected 24 fresh reference poses from four different families')
    return manifest, rows, families

renderer.STUDY = HERE
renderer.PHASES['fresh'] = ('fresh', 'holdout', 'examples.json', 4)
renderer.CAMERAS['fresh'] = ((-48., 9., 2.72, 30.5, .7), (16., 25., 2.93, 31., -.4), (66., 16., 2.85, 30., .3))
renderer.scene_tools.PALETTES['fresh'] = (
    ((.43,.29,.21),(.19,.36,.52),(.33,.23,.18),(.51,.47,.34),(.58,.62,.67)),
    ((.59,.42,.34),(.42,.29,.34),(.24,.37,.32),(.39,.47,.49),(.64,.63,.53)),
    ((.34,.24,.18),(.40,.39,.20),(.23,.26,.40),(.49,.33,.44),(.53,.59,.60)),
    ((.48,.34,.24),(.29,.22,.41),(.36,.36,.28),(.49,.45,.37),(.62,.53,.58)),
)
renderer.rows_for_phase = rows_for_phase
renderer.render('fresh', ('plain', 'varied'), False)
