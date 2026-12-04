"""Predict an absolute native pose from the local L4 runtime bundle."""

import argparse
from pathlib import Path

from .predict import load_asset_paths, run


def main():
    root = argparse.ArgumentParser(description=__doc__)
    root.add_argument("command", choices=("predict", "predict-l5"))
    for name in ("observations", "initial-pose", "assets", "checkpoint", "output"):
        root.add_argument(f"--{name}", required=True, type=lambda value: Path(value).resolve())
    args = root.parse_args()
    if args.command == "predict-l5":
        from ..assets.roundtrip import read_json
        from .l5 import run as predict_l5
        entries = read_json(args.assets)
        if set(entries) != {"cad", "template", "surfaces"}:
            root.error("L5 prediction assets require CAD, template and finite surfaces")
        assets = {k: (args.assets.parent / value).resolve() for k, value in entries.items()}
        predict_l5(args.observations, args.initial_pose, assets, args.checkpoint, args.output)
    else:
        assets = load_asset_paths(args.assets, ("cad", "template"))
        run(args.observations, args.initial_pose, assets, args.checkpoint, args.output)


if __name__ == "__main__":
    main()
