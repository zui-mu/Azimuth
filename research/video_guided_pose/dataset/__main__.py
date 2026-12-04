"""Build or verify the local L4 pose data partitions."""

import argparse
from pathlib import Path

from ..model.predict import load_asset_paths
from .inventory import build
from .prepare import prepare, verify_dataset


def main():
    root = argparse.ArgumentParser(description=__doc__)
    sub = root.add_subparsers(dest="command", required=True)
    for command, paths in (("inventory", ("sources", "output")), ("prepare", ("inventory", "protocol", "output")),
                           ("verify", ("dataset",))):
        child = sub.add_parser(command)
        for name in (*paths, "assets"):
            child.add_argument(f"--{name}", required=True, type=lambda value: Path(value).resolve())
    args = root.parse_args()
    required = ("cad", "template", "track", "manifest", "blender", "detector") if args.command == "prepare" else ("cad", "template")
    assets = load_asset_paths(args.assets, required)
    if args.command == "inventory":
        build(args.sources, assets, args.output)
    elif args.command == "prepare":
        prepare(args.inventory, args.protocol, assets, args.output)
    else:
        return 0 if verify_dataset(args.dataset, assets) else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
