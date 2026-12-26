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

from azimuth.core.assets import (asset_status_manifest, configure_asset_root,
                                 course_root)
from azimuth.core.asset_preparation import standalone_plan
from azimuth.pipeline import run_case, run_demo, verify_only
from azimuth.presentation.blender_export import export_run_or_demo
from azimuth.report import generate_report
from azimuth.runtime_config import apply_runtime_config


CASES = ("fresh_rest", "fresh_lap", "test_high")


class CourseParser(ArgumentParser):
    def parse_args(self, *args, **kwargs):
        parsed = super().parse_args(*args, **kwargs)
        if parsed.solver_policy is None:
            parsed.solver_policy = "obstacle_v5" if parsed.candidate else "legacy"
        return parsed


def build_parser():
    parser = CourseParser(description="Azimuth standalone course interaction runtime")
    parser.add_argument("--verify-profile", choices=("A", "P3", "D300"))
    parser.add_argument("--verify-only", action="store_true",
                        help="verify source, assets, weights and model loading without inference")
    parser.add_argument("--asset-plan", action="store_true",
                        help="print the standalone course asset preparation plan")
    parser.add_argument("--case", choices=CASES,
                        help="run one of the three registered example cases")
    parser.add_argument("--demo-all", action="store_true",
                        help="run all three cases, comparison visuals and offline HTML report in one command")
    parser.add_argument("--export-blender", action="store_true",
                        help="after inference, export editable Blender scenes and previews")
    parser.add_argument("--export-result", type=Path,
                        help="export an existing result directory to Blender without rerunning inference")
    parser.add_argument("--blender", type=Path, help="explicit Blender executable path")
    parser.add_argument("--views", type=Path, help="registered three-view input directory")
    parser.add_argument("--furniture", type=Path, help="furniture descriptor JSON")
    parser.add_argument("--output", type=Path, help="new output directory")
    parser.add_argument("--asset-root", type=Path, help="explicit authoritative asset root")
    parser.add_argument("--asset-mode", choices=("development", "standalone"),
                        help="development project assets or course-local assets layout")
    parser.add_argument("--config", type=Path,
                        help="runtime JSON config; supported fields: torch_threads, torch_interop_threads, opencv_threads")
    parser.add_argument("--camera-id", action="append", dest="camera_ids",
                        help="ordered camera id; repeat exactly three times")
    from azimuth.candidates import CHOICES
    parser.add_argument("--candidate", choices=CHOICES)
    parser.add_argument("--solver-policy",
                        choices=("legacy", "improved", "semantic", "semantic_ik", "improved_v2", "improved_v3",
                                 "stable_v4", "joint_v4", "seat_v5", "obstacle_v5", "constrained_v5",
                                 "seat_recovery_v5"),
                        default=None,
                        help="geometric refiner policy; legacy preserves the previous solver semantics")
    parser.add_argument("--decoder-checkpoint", type=Path,
                        help="Course-6 or receipt-pinned Course-8.3 candidate decoder checkpoint; default original decoder_30")
    parser.add_argument("--local-checkpoint", type=Path,
                        help="validated Course-8 Local candidate checkpoint; default original local.pt")
    parser.add_argument("--regression-checkpoint", type=Path,
                        help="validated Course-8.1 Regression candidate checkpoint; default original regress900")
    parser.add_argument("--allow-diagnostic-checkpoint", action="store_true")
    parser.add_argument("--gate-checkpoint", type=Path,
                        help="validated Course-8.2 Gate candidate checkpoint; default original gate_240")
    parser.add_argument("--model-bundle", type=Path, help="externally pinned four-model manifest")
    return parser


def main(argv=None):
    supplied = list(sys.argv[1:] if argv is None else argv)
    if '--pipeline' in supplied or '--pipeline=general' in supplied:
        from azimuth.general.pipeline import main as general
        return general(supplied)
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.verify_profile:
        if any(v for k, v in vars(args).items() if k not in {
                "verify_profile", "asset_mode", "asset_root", "config", "solver_policy"}) or args.solver_policy != "legacy":
            parser.error("--verify-profile requires a separate invocation without inference overrides")
        try:
            from azimuth.deployment import verify_profile
            configure_asset_root(args.asset_root, mode=args.asset_mode)
            print(json.dumps(verify_profile(args.verify_profile, args.config), ensure_ascii=False))
            return 0
        except Exception as exc:
            print(f"Profile verification failed: {exc}", file=sys.stderr)
            return 1
    if args.candidate and (args.solver_policy not in (None, "obstacle_v5") or any((
            args.model_bundle, args.demo_all, args.export_result, args.verify_only, args.asset_plan,
            args.allow_diagnostic_checkpoint, args.local_checkpoint, args.regression_checkpoint,
            args.gate_checkpoint, args.decoder_checkpoint))):
        parser.error("candidate requires single inference, obstacle_v5 and no overrides")
    if args.model_bundle and any((args.decoder_checkpoint, args.regression_checkpoint,
                                  args.local_checkpoint, args.gate_checkpoint,
                                  args.allow_diagnostic_checkpoint, args.verify_only,
                                  args.asset_plan, args.export_result)):
        parser.error("model bundle requires standalone inference without checkpoint overrides")
    if args.allow_diagnostic_checkpoint and not (args.gate_checkpoint or args.decoder_checkpoint):
        parser.error("--allow-diagnostic-checkpoint requires --gate-checkpoint or --decoder-checkpoint")
    if args.camera_ids is not None and len(args.camera_ids) != 3:
        parser.error("--camera-id must occur three times")
    if args.asset_plan:
        configure_asset_root(args.asset_root, mode=args.asset_mode or "development")
        print(json.dumps(standalone_plan() if args.asset_mode != "standalone" else standalone_plan(),
                         indent=2, ensure_ascii=False, allow_nan=False))
        return 0
    if args.verify_only:
        if args.case or args.demo_all or args.views or args.furniture or args.output or args.camera_ids or args.export_result or args.export_blender or args.decoder_checkpoint or args.local_checkpoint or args.regression_checkpoint or args.gate_checkpoint:
            parser.error("--verify-only cannot be combined with inference inputs")
        try:
            configure_asset_root(args.asset_root, mode=args.asset_mode)
            apply_runtime_config(args.config)
            result = verify_only(args.config)
        except Exception as exc:
            print(f"verify-only failed: {exc}", file=sys.stderr)
            return 1
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return 0
    if args.export_result is not None:
        if args.case or args.demo_all or args.views or args.furniture or args.output or args.camera_ids or args.decoder_checkpoint or args.local_checkpoint or args.regression_checkpoint or args.gate_checkpoint:
            parser.error("--export-result cannot be combined with inference inputs or candidate checkpoints")
        try:
            configure_asset_root(args.asset_root, mode=args.asset_mode)
            result = export_run_or_demo(args.export_result, blender=args.blender)
            root = Path(args.export_result).resolve()
            if (root / "result.npz").is_file():
                case = json.loads((root / "run.json").read_text(encoding="utf-8")).get("case", root.name)
                generate_report(root, {case: root}, single_case=True)
            else:
                case_dirs = {p.name: p for p in sorted(root.iterdir())
                             if p.is_dir() and (p / "result.npz").is_file()}
                generate_report(root, case_dirs)
        except Exception as exc:
            print(f"Blender export failed: {exc}", file=sys.stderr)
            traceback.print_exc()
            return 1
        print(json.dumps({"status": "exported", "result": str(Path(args.export_result).resolve()),
                          "exported_cases": sorted(result)}, ensure_ascii=False))
        return 0
    if args.demo_all and (args.case or args.views or args.furniture):
        parser.error("--demo-all cannot be combined with --case or --views/--furniture")
    if args.demo_all and args.camera_ids is not None:
        parser.error("--demo-all does not accept per-case --camera-id")
    if args.case and (args.views or args.furniture):
        parser.error("--case cannot be combined with --views/--furniture")
    if bool(args.views) != bool(args.furniture):
        parser.error("--views and --furniture must be supplied together")
    if not args.demo_all and args.case is None and not args.views:
        parser.error("provide --case, --demo-all, --views with --furniture, --verify-only or --asset-plan")
    try:
        configure_asset_root(args.asset_root, mode=args.asset_mode)
        runtime_config = apply_runtime_config(args.config)
        if args.model_bundle:
            from azimuth.bundle import resolve_bundle
            vars(args).update(resolve_bundle(args.model_bundle))
    except Exception as exc:
        print(f"configuration failed: {exc}", file=sys.stderr)
        return 2
    try:
        if args.demo_all:
            output = args.output
            if output is not None:
                output = Path(output).resolve()
            result_dir = run_demo(CASES, output, config_path=args.config,
                                  policy=args.solver_policy, decoder_checkpoint=args.decoder_checkpoint,
                                  local_checkpoint=args.local_checkpoint,
                                  regression_checkpoint=args.regression_checkpoint,
                                  gate_checkpoint=args.gate_checkpoint,
                                  allow_diagnostic_checkpoint=args.allow_diagnostic_checkpoint)
        else:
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
            result_dir = run_case(views, furniture, output, camera_ids=args.camera_ids,
                                  config_path=args.config, policy=args.solver_policy, candidate=args.candidate,
                                  decoder_checkpoint=args.decoder_checkpoint,
                                  local_checkpoint=args.local_checkpoint,
                                  regression_checkpoint=args.regression_checkpoint,
                                  gate_checkpoint=args.gate_checkpoint,
                                  allow_diagnostic_checkpoint=args.allow_diagnostic_checkpoint)
    except Exception as exc:
        print(f"course runtime failed: {exc}", file=sys.stderr)
        traceback.print_exc()
        return 1
    if args.export_blender:
        try:
            exported = export_run_or_demo(result_dir, blender=args.blender)
            if (Path(result_dir) / "result.npz").is_file():
                case = json.loads((Path(result_dir) / "run.json").read_text(encoding="utf-8")).get(
                    "case", Path(result_dir).name)
                generate_report(Path(result_dir), {case: Path(result_dir)}, single_case=True)
            else:
                case_dirs = {p.name: p for p in sorted(Path(result_dir).iterdir())
                             if p.is_dir() and (p / "result.npz").is_file()}
                generate_report(Path(result_dir), case_dirs)
        except Exception as exc:
            print(f"Blender export failed (inference outputs preserved): {exc}", file=sys.stderr)
            traceback.print_exc()
            return 1
    print(json.dumps({"status": "success", "output": str(result_dir),
                      "runtime_config": runtime_config,
                      "asset_mode": asset_status_manifest()["mode"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
