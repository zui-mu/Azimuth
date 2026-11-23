"""Render the reserved bench and camera pairings in the study directory."""
from pathlib import Path
import sys

root = Path(__file__).resolve().parent
sys.path.insert(0,str(root.with_name("paired_height_study")))
import render_pairs as renderer

renderer.HERE = root
renderer.RIGS["blind"] = ((-66,19,2.94,30.42,-.3),(11,13,2.9,31.3,.11),(58,22,2.99,30.94,.22))
renderer.PALETTES["blind"] = (
    ((.48,.29,.20),(.22,.34,.44),(.29,.38,.26),(.62,.50,.57),(.45,.58,.50)),
    ((.39,.28,.36),(.42,.34,.20),(.24,.35,.41),(.58,.46,.35),(.59,.66,.63)),
)
renderer.render("blind")
