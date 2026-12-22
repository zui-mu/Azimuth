"""Repeatable post-seal historical equivalence check CLI (never imported by inference)."""

from __future__ import annotations

from argparse import ArgumentParser
import json
from pathlib import Path
import sys

COURSE_ROOT = Path(__file__).resolve().parents[1]
if str(COURSE_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(COURSE_ROOT / "src"))

from azimuth.history_equivalence import verify_run_dir
from azimuth.report import generate_report


def main(argv=None):
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--baseline-dir", required=True, type=Path)
    parser.add_argument("--comparison", type=Path)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--regenerate-report", action="store_true")
    args = parser.parse_args(argv)
    result, cases = verify_run_dir(args.run_dir, args.baseline_dir,
                                   comparison_path=args.comparison, manifest_path=args.manifest)
    output = args.output or (args.run_dir / "historical_equivalence.json")
    output.write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                      encoding="utf-8")
    if args.regenerate_report:
        if (args.run_dir / "result.npz").is_file():
            case = json.loads((args.run_dir / "run.json").read_text(encoding="utf-8")).get("case", args.run_dir.name)
            generate_report(args.run_dir, {case: args.run_dir}, single_case=True)
        else:
            generate_report(args.run_dir, {case: args.run_dir / case for case in cases})
    print(json.dumps({"status": result["status"], "output": str(output),
                      "cases": {case: row["equivalent"] for case, row in cases.items()}},
                     ensure_ascii=False))
    return 0 if result["status"] == "VERIFIED_EQUIVALENT" else 3


if __name__ == "__main__":
    raise SystemExit(main())
