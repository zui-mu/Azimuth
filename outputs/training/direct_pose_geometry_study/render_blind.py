"""Render reserved poses from unused calibrated rigs with reserved backgrounds."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.with_name('paired_foot_study')))
import render_pairs as renderer

renderer.HERE = HERE
renderer.RIGS['blind'] = ((-57,14,2.855,30.75,-.35),(-13,22,2.915,30.35,.32),(60,17,2.865,29.85,.18))
renderer.renderer.scene_tools.PALETTES['blind'] = (
    ((.41,.28,.19),(.33,.42,.18),(.22,.20,.29),(.63,.48,.39),(.48,.59,.64)),
    ((.51,.34,.25),(.25,.20,.38),(.23,.31,.36),(.27,.45,.28),(.62,.56,.68)),
)
renderer.render('blind')
