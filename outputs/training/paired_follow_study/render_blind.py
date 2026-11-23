"""Render the reserved bench with new camera calibration and palettes."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.with_name("paired_height_study")))
import render_pairs as renderer

renderer.HERE = ROOT
renderer.RIGS["blind"] = ((-63,16,2.91,30.37,.25),(5,19,2.92,30.86,-.12),(57,13,2.87,31.04,.31))
renderer.PALETTES["blind"] = (
    ((.48,.31,.28),(.29,.41,.33),(.33,.26,.40),(.64,.53,.42),(.47,.63,.59)),
    ((.42,.36,.23),(.32,.36,.49),(.39,.31,.24),(.56,.50,.48),(.59,.60,.45)),
)
renderer.render("blind")
