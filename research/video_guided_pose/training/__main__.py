"""Run the L4 development study or the registered L5 paired training."""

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
    child = sub.add_parser("fit-l5")
    for name in ("dataset", "protocol", "output"):
        child.add_argument(f"--{name}", required=True, type=lambda v: Path(v).resolve())
    mode = child.add_mutually_exclusive_group(required=True)
    mode.add_argument("--zero-update", action="store_true")
    mode.add_argument("--start-training", action="store_true")
    child.add_argument("--resume", action="store_true", help="Resume the same authorized paired run")
    from .l5_score import add_score_parser, score_l5
    add_score_parser(sub)
    args = root.parse_args()
    if args.command == "verify-protocol":
        from .l5 import verify_protocol
        return 0 if verify_protocol(args.protocol,args.dataset,args.output) else 1
    if args.command == "fit-l5":
        from .l5_run import fit_l5
        if args.resume and args.zero_update:
            root.error("--resume requires --start-training")
        ready = fit_l5(args.dataset, args.protocol, args.output, zero_update=args.zero_update,
                       resume=args.resume, authorize=args.start_training)
        return 0 if ready else 1
    if args.command == "score-l5":
        return score_l5(args)
    if args.command == "fit":
        assets = load_asset_paths(args.assets, ("cad", "template"))
        return 0 if fit(args.dataset, assets, args.protocol, args.output) else 1
    evaluate(args.dataset, args.predictions, args.zero, args.output, args.physics)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
