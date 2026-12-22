"""Azimuth course command line entry."""

from __future__ import annotations

from argparse import ArgumentParser
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import traceback

COURSE_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(COURSE_ROOT / "src"))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

from azimuth.core.assets import configure_asset_root, course_root
from azimuth.pipeline import run_case, verify_only


CASES = ("fresh_rest", "fresh_lap", "test_high")


def build_parser():
    parser = ArgumentParser(description="Azimuth standalone course interaction runtime")
    parser.add_argument("--verify-only", action="store_true",
                        help="verify source, assets, weights and model loading without inference")
    parser.add_argument("--case", choices=CASES,
                        help="run one of the three registered example cases")
    parser.add_argument("--views", type=Path, help="registered three-view input directory")
    parser.add_argument("--furniture", type=Path, help="furniture descriptor JSON")
    parser.add_argument("--output", type=Path, help="new output directory")
    parser.add_argument("--asset-root", type=Path, help="explicit authoritative asset root")
    parser.add_argument("--config", type=Path, help="optional runtime config JSON to record")
    parser.add_argument("--camera-id", action="append", dest="camera_ids",
                        help="ordered camera id; repeat exactly three times")
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.camera_ids is not None and len(args.camera_ids) != 3:
        parser.error("--camera-id must occur three times")
    if args.verify_only:
        if args.case or args.views or args.furniture or args.output or args.camera_ids:
            parser.error("--verify-only cannot be combined with inference inputs")
        configure_asset_root(args.asset_root)
        try:
            result = verify_only(args.config)
        except Exception as exc:
            print(f"verify-only failed: {exc}", file=sys.stderr)
            return 1
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return 0
    if args.case and (args.views or args.furniture):
        parser.error("--case cannot be combined with --views/--furniture")
    if bool(args.views) != bool(args.furniture):
        parser.error("--views and --furniture must be supplied together")
    if args.case is None and not args.views:
        parser.error("provide --case, or --views with --furniture, or --verify-only")
    if args.config is not None:
        try:
            config = json.loads(args.config.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            print(f"invalid --config: {exc}", file=sys.stderr)
            return 2
        if not isinstance(config, dict):
            print("invalid --config: expected a JSON object", file=sys.stderr)
            return 2
    configure_asset_root(args.asset_root)
    if args.case:
        views = course_root() / "examples" / "cases" / args.case
        furniture = course_root() / "examples" / "furniture" / "armchair_high" / "furniture.json"
        case_name = args.case
    else:
        views, furniture = args.views, args.furniture
        case_name = Path(args.views).name
    if args.output is not None:
        output = args.output
    else:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        output = course_root() / "results" / f"{case_name}-{stamp}"
    try:
        result_dir = run_case(views, furniture, output,
                              camera_ids=args.camera_ids, config_path=args.config)
    except Exception as exc:
        print(f"course runtime failed: {exc}", file=sys.stderr)
        traceback.print_exc()
        return 1
    print(json.dumps({"status": "success", "output": str(result_dir)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
