"""Run a v2 geometry plan or an explicitly identified legacy seed diagnostic."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys

from azimuth.body import BodyModel
from .assets import FurnitureAsset, JointLimits
from .evaluate import Plan, run_plan, summarize
from .generator import Seeds

ROOT = Path(__file__).resolve().parents[2]


def _write(path, obj):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(obj, stream, allow_nan=False, indent=2)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--assets", type=Path, default=ROOT / "model")
    parser.add_argument("--regions", type=Path)
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--seeds", type=int, nargs="+", default=[2026, 2027])
    parser.add_argument("--holdout", nargs="+", default=["touch_back"])
    parser.add_argument("--mode", choices=("geometry_only", "reference_seed_diagnostic"),
                        default="geometry_only")
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--objective", choices=("legacy", "finite"), default="finite")
    argv = list(sys.argv[1:] if argv is None else argv)
    args = parser.parse_args(argv)
    if (args.mode == "geometry_only") != (args.reference is None):
        parser.error("--reference is required exclusively for reference_seed_diagnostic")
    plan = Plan(tuple(args.seeds), tuple(args.holdout), args.steps, args.mode, args.objective)
    root = args.assets
    template, bounds = root / "smplx/SMPLX_NEUTRAL.npz", root / "joint_limits.json"
    out = args.report
    if out.exists():
        raise SystemExit(f"refusing to overwrite {out}")
    out.mkdir(parents=True)
    plan.save(out / "plan.json")
    plan = Plan.load(out / "plan.json")
    body = BodyModel(template)
    chair = FurnitureAsset.load(root / "chair.json", args.regions or root / "chair_regions.json")
    limits = JointLimits.load(bounds)
    seeds = Seeds.load(args.reference) if args.reference is not None else None

    def persist(row):
        case = out / (row["spec_id"] + "-" + str(row["seed"]))
        case.mkdir()
        trace = row["trace"]
        for name, q, t, receipt in (("initial", trace["initial_pose"], trace["initial_translation"],
                                    trace["initial_report"]),
                                   ("final", row["pose"], row["translation"], row["verifier_report"])):
            _write(case / (name + ".json"), dict(pose=q, translation=t, verifier_report=receipt))
        _write(case / "trace.json", trace)
        print(case.name, row["actual_steps"], row["accepted"], row["reasons"], flush=True)

    command = subprocess.list2cmdline([sys.executable, "-B", "-m", "furniture_placement", *argv])
    registry = run_plan(plan, body, chair, limits, seeds, template, command,
                        limits_path=bounds, on_record=persist)
    summary = summarize(registry)
    _write(out / "registry.json", registry)
    _write(out / "summary.json", summary)
    digest = sha256((out / "registry.json").read_bytes()).hexdigest()
    (out / "registry.sha256").write_text(digest + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
