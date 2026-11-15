"""Azimuth command line interface."""
import argparse
import json
from pathlib import Path

from .case import verify_case
from .reconstruct import reconstruct_case, summarize


def main():
    parser = argparse.ArgumentParser(description="Azimuth seated reconstruction")
    commands = parser.add_subparsers(dest="command", required=True)
    verify = commands.add_parser("verify-case", help="Check calibrated renders against synthetic reference points")
    verify.add_argument("--case", type=Path, required=True)
    verify.add_argument("--output", type=Path, required=True)

    reconstruct = commands.add_parser("reconstruct-joints", help="Detect and triangulate 12 body joints")
    reconstruct.add_argument("--case", type=Path, required=True)
    reconstruct.add_argument("--output", type=Path, required=True)
    reconstruct.add_argument("--model", type=Path, required=True)
    reconstruct.add_argument("--min-visibility", type=float, default=0.5)
    reconstruct.add_argument("--max-error-px", type=float, default=10.0)
    reconstruct.add_argument("--evaluate", action="store_true", help="Compare the result with a synthetic reference")
    fit = commands.add_parser("fit-pose", help="Fit the SMPL-X body to image detections")
    fit.add_argument("--case", type=Path, required=True)
    fit.add_argument("--observations", type=Path, required=True)
    fit.add_argument("--model", type=Path, required=True)
    fit.add_argument("--chair", type=Path, required=True)
    fit.add_argument("--output", type=Path, required=True)
    fit.add_argument("--mode", choices=("image_only", "collision", "contact"), default="image_only")
    fit.add_argument("--evaluate", action="store_true")
    args = parser.parse_args()

    if args.command == "verify-case":
        metrics = verify_case(args.case, args.output)
    elif args.command == "fit-pose":
        from .fit import fit_case

        metrics = fit_case(args.case, args.observations, args.model, args.chair, args.output,
                           mode=args.mode, evaluate=args.evaluate)
    else:
        observations, joints = reconstruct_case(
            args.case, args.model, args.output, args.min_visibility, args.max_error_px
        )
        metrics = summarize(observations, joints)
        if args.evaluate:
            from .evaluate import evaluate_detection

            metrics = evaluate_detection(args.case, args.output, observations, joints)
    print(json.dumps(metrics, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
