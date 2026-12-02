"""Run the pre-registered placement plan and write the registry.

Usage, from the repository `research` directory:

    python -B -m furniture_placement --report <new directory>

The plan is written before the run; the registry, the summary and the report
are written afterwards. Nothing here may change a verdict.
"""

import argparse
from hashlib import sha256
import json
from pathlib import Path

from . import thresholds as th
from .assets import FurnitureAsset, JointLimits
from .evaluate import Plan, run_plan, summarize

ROOT = Path(__file__).resolve().parents[2]
COMMAND = "python -B -m furniture_placement --report <directory>"


def main():
    parser = argparse.ArgumentParser(description="Furniture placement baseline")
    parser.add_argument("--report", type=Path, required=True,
                        help="new directory for the registry and report")
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--seeds", type=int, nargs="+", default=[2026, 2027])
    parser.add_argument("--holdout", type=str, nargs="+", default=["touch_back"])
    args = parser.parse_args()

    report_dir = args.report
    if report_dir.exists():
        raise SystemExit(f"refusing to overwrite {report_dir}")
    report_dir.mkdir(parents=True)

    plan = Plan(tuple(args.seeds), tuple(args.holdout), args.steps)
    plan.save(report_dir / "plan.json")

    from azimuth.body import BodyModel
    from .generator import Seeds

    body = BodyModel(ROOT / "model/smplx/SMPLX_NEUTRAL.npz")
    furniture = FurnitureAsset.load(ROOT / "model/chair.json",
                                     ROOT / "model/chair_regions.json")
    limits = JointLimits.load(ROOT / "model/joint_limits.json")
    seeds = Seeds.load(ROOT / "model/seated_pose.npz")
    registry = run_plan(plan, body, furniture, limits, seeds,
                        ROOT / "model/smplx/SMPLX_NEUTRAL.npz", COMMAND)
    summary = summarize(registry)

    (report_dir / "registry.json").write_text(
        json.dumps(registry, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    (report_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    digest = sha256((report_dir / "registry.json").read_bytes()).hexdigest()
    (report_dir / "registry.sha256").write_text(digest + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
