"""Render the independent lower-limb test from new calibrated angles."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.with_name("paired_height_study")))
import render_pairs as renderer

renderer.HERE = HERE
renderer.RIGS["blind"] = ((-67,15,2.88,30.38,.26),(2,24,2.98,31.12,-.19),(60,17,2.94,30.66,.32))
renderer.PALETTES["blind"] = (
    ((.38,.29,.23),(.27,.32,.44),(.36,.26,.35),(.63,.52,.41),(.60,.62,.52)),
    ((.47,.32,.27),(.34,.36,.22),(.31,.27,.40),(.56,.45,.53),(.52,.64,.62)),
)
renderer.render("blind")
