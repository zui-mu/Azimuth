"""Photograph new references with disjoint calibrated camera rigs and room colors."""
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.with_name('paired_foot_study')))
import render_pairs as renderer

renderer.HERE=HERE
renderer.RIGS['blind']=((-54,17,2.825,30.85,.14),(-9,12,2.945,30.25,-.32),(55,23,2.875,31.05,.22))
renderer.renderer.scene_tools.PALETTES['blind']=(
    ((.57,.37,.27),(.19,.32,.43),(.39,.27,.22),(.56,.52,.35),(.47,.63,.60)),
    ((.38,.23,.16),(.53,.31,.18),(.15,.27,.32),(.48,.34,.47),(.66,.64,.53)),
)
renderer.render('blind')
