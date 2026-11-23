"""Render the reserved contact test with different cameras and room colours."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.with_name("paired_height_study")))
import render_pairs as renderer

renderer.HERE = HERE
renderer.RIGS["blind"] = ((-69,20,2.89,30.75,.22),(-5,13,2.96,30.52,-.31),(61,26,3.01,31.12,.17))
renderer.PALETTES["blind"] = (
    ((.38,.28,.23),(.37,.29,.34),(.29,.40,.29),(.62,.49,.49),(.48,.60,.52)),
    ((.45,.36,.22),(.31,.38,.47),(.31,.29,.37),(.52,.59,.44),(.61,.53,.62)),
)
renderer.render("blind")
