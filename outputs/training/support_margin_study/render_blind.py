"""Render the independent lower-limb test from new calibrated angles."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.with_name("paired_height_study")))
import render_pairs as renderer

renderer.HERE = HERE
renderer.RIGS["blind"] = ((-71,21,2.89,30.97,.20),(4,23,3.02,31.40,-.21),(63,18,2.87,30.73,.29))
renderer.PALETTES["blind"] = (
    ((.33,.25,.38),(.24,.35,.42),(.36,.31,.25),(.58,.48,.38),(.61,.64,.55)),
    ((.41,.29,.25),(.30,.35,.26),(.27,.32,.39),(.55,.47,.55),(.54,.63,.62)),
)
renderer.render("blind")


