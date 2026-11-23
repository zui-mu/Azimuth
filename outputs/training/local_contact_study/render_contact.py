"""Render contact-study triplets while matching views and looks within each layout pair."""
import argparse
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(HERE.with_name("paired_height_study")))
import render_pairs as renderer

RIGS = {
    "train": ((-75,18,2.91,30.18,.31),(-47,14,2.84,30.49,-.17),(-20,19,2.96,30.87,.16),
              (18,15,2.92,30.31,-.23),(44,17,2.87,30.58,.27),(71,22,2.99,30.91,-.28)),
    "val": ((-65,19,2.97,30.61,.17),(3,21,2.91,30.47,-.24),(57,14,2.96,31.03,.09)),
    "blind": ((-69,12,2.89,30.77,-.19),(8,26,2.94,31.02,.21),(64,16,2.97,31.21,-.24)),
    "pilot_train": ((-73,19,2.96,30.25,.22),(-48,13,2.85,30.38,-.19),(-18,18,2.93,30.97,.28),
                    (16,17,2.92,30.39,-.31),(43,16,2.92,30.41,.24),(70,20,2.95,30.68,-.33)),
    "pilot_val": ((-61,15,2.93,30.33,.18),(2,22,2.86,30.71,-.21),(61,12,2.96,30.79,.25)),
    "camera_probe": ((-82,14,2.93,30.77,.18),(16,28,3.04,31.07,-.27),(72,12,2.99,31.11,.21)),
}

PALETTES = {
    "train": (((.42,.34,.24),(.31,.24,.42),(.21,.37,.31),(.59,.48,.39),(.48,.61,.61)),
              ((.48,.36,.26),(.46,.27,.23),(.32,.34,.39),(.65,.52,.57),(.67,.58,.42))),
    "val": (((.52,.29,.22),(.19,.35,.34),(.38,.29,.25),(.61,.46,.45),(.56,.62,.54)),
            ((.44,.35,.34),(.26,.25,.42),(.29,.33,.22),(.49,.59,.42),(.62,.55,.59))),
    "blind": (((.51,.32,.35),(.31,.37,.37),(.34,.29,.39),(.53,.54,.40),(.49,.63,.64)),
              ((.43,.36,.24),(.44,.35,.23),(.21,.32,.34),(.61,.47,.48),(.54,.63,.51))),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--axis", choices=("camera", "pose", "geometry"))
    parser.add_argument("splits", nargs="*")
    args = parser.parse_args(sys.argv[sys.argv.index("--")+1:] if "--" in sys.argv else [])
    if args.axis:
        renderer.HERE = HERE / "axis" / args.axis
        renderer.RIGS["blind"] = RIGS["camera_probe"] if args.axis == "camera" else tuple(
            RIGS["train"][i] for i in (0, 2, 5))
        renderer.PALETTES["blind"] = PALETTES["train"]
        renderer.render("blind")
        return
    renderer.HERE = HERE / "pilot" if args.pilot else HERE
    for split in args.splits or (("train", "val") if args.pilot else ("train", "val", "blind")):
        rig = f"pilot_{split}" if args.pilot else split
        renderer.RIGS[split] = RIGS[rig]
        renderer.PALETTES[split] = PALETTES[split]
        renderer.render(split)


if __name__ == "__main__":
    main()

