"""Render the independent lower-limb test from new calibrated angles."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.with_name("paired_height_study")))
import render_pairs as renderer

renderer.HERE = HERE
renderer.RIGS["blind"] = ((-73,18,2.90,30.56,.22),(-4,27,3.01,31.28,-.23),(66,16,2.96,30.82,.28))
renderer.PALETTES["blind"] = (
    ((.38,.29,.23),(.27,.32,.44),(.36,.26,.35),(.63,.52,.41),(.60,.62,.52)),
    ((.47,.32,.27),(.34,.36,.22),(.31,.27,.40),(.56,.45,.53),(.52,.64,.62)),
)
renderer.render("blind")

