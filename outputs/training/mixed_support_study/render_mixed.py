"""Render independently calibrated train, validation and test image triplets."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.with_name("paired_height_study")))
import render_pairs as renderer

renderer.HERE = HERE
renderer.RIGS.update({
    "train": ((-74,14,2.92,30.12,-.32),(-46,23,2.94,30.25,.25),(-16,10,2.82,30.6,-.22),
              (20,19,2.91,30.43,.18),(46,12,2.93,30.86,-.25),(72,22,2.98,30.47,.24)),
    "val": ((-61,13,2.84,31.11,.18),(3,19,2.89,30.57,-.24),(55,23,2.98,30.73,.15)),
    "blind": ((-65,21,2.92,31.17,-.27),(10,14,2.92,30.69,.32),(62,18,2.86,30.44,-.13)),
})
renderer.PALETTES["train"] = (
    ((.43,.34,.25),(.34,.27,.40),(.21,.36,.30),(.55,.45,.45),(.54,.65,.58)),
    ((.51,.38,.30),(.29,.36,.41),(.37,.23,.28),(.62,.55,.47),(.64,.52,.67)),
)
renderer.PALETTES["val"] = (
    ((.49,.34,.30),(.24,.35,.41),(.39,.34,.23),(.61,.47,.51),(.52,.62,.61)),
    ((.42,.38,.27),(.37,.26,.42),(.23,.42,.37),(.59,.58,.43),(.57,.50,.66)),
)
renderer.PALETTES["blind"] = (
    ((.40,.29,.22),(.25,.37,.34),(.35,.30,.42),(.65,.50,.41),(.48,.64,.59)),
    ((.45,.37,.33),(.31,.25,.41),(.25,.35,.34),(.57,.56,.42),(.61,.54,.62)),
)
for split in (sys.argv[sys.argv.index("--")+1:] if "--" in sys.argv else renderer.RIGS):
    renderer.render(split)
