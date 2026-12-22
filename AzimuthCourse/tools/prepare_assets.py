"""Standalone asset preparation plan/verification CLI.

Default invocation only prints the plan. Pass --execute with explicit authorization
to copy source assets into the course-local layout.
"""

from __future__ import annotations

from argparse import ArgumentParser
import json
from pathlib import Path
import sys

COURSE_ROOT = Path(__file__).resolve().parents[1]
if str(COURSE_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(COURSE_ROOT / "src"))

from azimuth.core.asset_preparation import (copy_standalone_assets, standalone_plan,
                                           verify_standalone_layout)


def main(argv=None):
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--plan", action="store_true")
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--copy-plan", action="store_true")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--source-root", type=Path)
    parser.add_argument("--target-root", type=Path)
    args = parser.parse_args(argv)
    if args.execute and not args.source_root:
        parser.error("--execute requires --source-root")
    if args.source_root:
        result = copy_standalone_assets(args.source_root, args.target_root, execute=args.execute)
    elif args.verify:
        result = {"verified_assets": len(verify_standalone_layout(args.target_root))}
    else:
        result = standalone_plan()
    print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
