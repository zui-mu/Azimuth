"""Render all checked references with disjoint calibrated rigs."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.with_name("paired_foot_study")))
import render_pairs as renderer

RIGS = {
    "train": ((-70, 13, 2.88, 29.9, -.1), (-43, 18, 2.86, 30.3, .3), (-19, 10, 2.84, 29.7, -.2),
              (17, 17, 2.89, 30.8, .2), (44, 13, 2.95, 30.2, .4), (69, 21, 2.93, 30.7, -.3)),
    "val": ((-57, 16, 2.81, 30.4, .22), (1, 13, 2.87, 30.1, -.27), (52, 19, 2.96, 30.3, .18)),
    "blind": ((-62, 18, 2.92, 31.1, .15), (8, 10, 2.88, 30.2, -.25), (59, 23, 2.96, 31.35, -.12)),
}

renderer.HERE = HERE
renderer.RIGS.update(RIGS)
renderer.renderer.scene_tools.PALETTES["blind"] = (
    ((.36, .29, .20), (.47, .35, .24), (.22, .24, .36), (.65, .44, .53), (.44, .67, .64)),
    ((.52, .31, .31), (.39, .47, .44), (.30, .39, .23), (.56, .50, .38), (.64, .56, .57)),
)
for phase in (sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else RIGS):
    renderer.render(phase)
