"""Train and independently score the registered L4 development run."""

import argparse
from pathlib import Path

from ..model.predict import load_asset_paths
from .evaluate import evaluate
from .fit import fit


def main():
    root = argparse.ArgumentParser(description=__doc__)
    sub = root.add_subparsers(dest="command", required=True)
    child = sub.add_parser("fit")
    for name in ("dataset", "assets", "protocol", "output"):
        child.add_argument(f"--{name}", required=True, type=lambda v: Path(v).resolve())
    child = sub.add_parser("evaluate")
    for name in ("dataset", "predictions", "zero", "output", "physics"):
        child.add_argument(f"--{name}", required=name != "physics", type=lambda v: Path(v).resolve())
    child = sub.add_parser("verify-protocol")
    for name in ("dataset", "protocol", "output"):
        child.add_argument(f"--{name}", required=True, type=lambda v: Path(v).resolve())
    args = root.parse_args()
    if args.command == "verify-protocol":
        from .l5 import verify_protocol
        return 0 if verify_protocol(args.protocol,args.dataset,args.output) else 1
    if args.command == "fit":
        assets = load_asset_paths(args.assets, ("cad", "template"))
        return 0 if fit(args.dataset, assets, args.protocol, args.output) else 1
    evaluate(args.dataset, args.predictions, args.zero, args.output, args.physics)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
