"""Render the response blind split with novel registered views and color choices."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(HERE.with_name("paired_height_study")))
import render_pairs as renderer

renderer.HERE = HERE
renderer.RIGS["blind"] = ((-77, 19, 2.92, 31.17, .19),
                          (-6, 25, 3.03, 30.83, -.17),
                          (70, 16, 2.94, 31.29, .25))
renderer.PALETTES["blind"] = (
    ((.40, .27, .28), (.28, .33, .45), (.29, .38, .28), (.58, .49, .42), (.52, .61, .57)),
    ((.53, .34, .29), (.39, .31, .24), (.29, .32, .45), (.58, .51, .60), (.47, .57, .59)),
)
renderer.render("blind")

