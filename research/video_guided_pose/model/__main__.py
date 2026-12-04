"""Predict an absolute native pose from the local L4 runtime bundle."""

import argparse
from pathlib import Path

from .predict import load_asset_paths, run


def main():
    root = argparse.ArgumentParser(description=__doc__)
    root.add_argument("command", choices=("predict",))
    for name in ("observations", "initial-pose", "assets", "checkpoint", "output"):
        root.add_argument(f"--{name}", required=True, type=lambda value: Path(value).resolve())
    args = root.parse_args()
    assets = load_asset_paths(args.assets, ("cad", "template"))
    run(args.observations, args.initial_pose, assets, args.checkpoint, args.output)


if __name__ == "__main__":
    main()
