"""Run local E1–E4 research workflows."""

import argparse
from datetime import datetime, timezone
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import torch

from .asset_contract import AssetError
from .assets.roundtrip import (
    EDIT_DEGREES, FAULTS, THRESHOLD_MM, ReloadMismatch, build, read_json, verify, write_json,
)


def arguments():
    root = argparse.ArgumentParser(description=__doc__, epilog=(
        "Additional workflows: camera-assets (E2), geometry-compare, geometry-fit and geometry-handoff (E3), "
        "video-kit and video-import (E4), furniture-capture and furniture-select (local MP4 handoff), "
        "asset-export-pose (L4). "
        "Run each workflow with --help to see its inputs."
    ))
    commands = root.add_subparsers(dest="command", required=True)
    for name in ("asset-roundtrip", "asset-verify"):
        parser = commands.add_parser(name)
        for field in ("blender", "cad", "template", "output"):
            parser.add_argument(f"--{field}", required=True, type=Path)
        if name == "asset-roundtrip":
            parser.add_argument("--body", required=True, type=Path)
            parser.add_argument("--reference-pose", required=True, type=Path)
        else:
            parser.add_argument("--manifest", required=True, type=Path)
            parser.add_argument("--no-preview", action="store_true")
            parser.add_argument("--test-fault", choices=FAULTS, help=argparse.SUPPRESS)
    args = root.parse_args()
    for field, value in vars(args).items():
        if isinstance(value, Path):
            setattr(args, field, value.resolve())
    return args


def negative_controls(args, manifest):
    negative = args.output / "negative"
    negative.mkdir()
    altered_cad = negative / "changed.obj"
    altered_cad.write_bytes(args.cad.read_bytes() + b"\n# integrity negative control\n")
    future_manifest = negative / "future.json"
    future = read_json(manifest)
    future["schema_version"] = "999.0"
    write_json(future_manifest, future)
    cases = {fault: (manifest, args.cad, args.template, ["--test-fault", fault], "reload_mismatch")
             for fault in FAULTS}
    cases["changed-cad"] = (manifest, altered_cad, args.template, [], "SHA-256 mismatch")
    cases["missing-template"] = (manifest, args.cad, negative / "missing.npz", [], "missing file")
    cases["unknown-schema"] = (future_manifest, args.cad, args.template, [], "unsupported schema_version")
    receipts = {}
    for name, (metadata, cad, template, extra, expected) in cases.items():
        output = negative / name
        command = [sys.executable, "-B", "-m", "video_guided_pose", "asset-verify",
                   "--blender", str(args.blender), "--manifest", str(metadata), "--cad", str(cad),
                   "--template", str(template), "--output", str(output), "--no-preview", *extra]
        begin = perf_counter()
        with (negative / f"{name}.log").open("w", encoding="utf-8") as log:
            result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, timeout=220, check=False)
        report = read_json(output / "reload_report.json")
        passed = result.returncode == 1 and (
            report["status"] == expected or report.get("reason", "").startswith(expected)
        )
        if name == "missing-armature":
            passed = passed and not report.get("binding_match", True)
        if name == "stale-corrective":
            phases = report.get("phases", {})
            errors = {phase: phases.get(phase, {}).get("vertices", {}).get("max_mm")
                      for phase in ("before", "edited", "restored")}
            passed = passed and all(error is not None for error in errors.values()) and (
                errors["before"] <= THRESHOLD_MM < errors["edited"] and errors["restored"] <= THRESHOLD_MM
            )
        receipts[name] = dict(passed=passed, command=command, exit_code=result.returncode,
                              observed=report["status"], reason=report.get("reason"),
                              seconds=perf_counter()-begin)
    write_json(args.output / "negative_controls.json", receipts)
    if not all(case["passed"] for case in receipts.values()):
        raise ReloadMismatch("One or more negative controls failed. See negative_controls.json.")
    return receipts


def write_report(output, report, negatives):
    rows = [
        "# E1 资产回读",
        "",
        "本次验收使用带骨架的 SMPL-X 原生 Blender 人体和原始桌子 OBJ。坐标误差在家具系中直接比较。",
        "",
        "| 阶段 | 55 关节最大误差 (mm) | 10,475 顶点最大误差 (mm) |",
        "| --- | ---: | ---: |",
    ]
    for name, metrics in report["phases"].items():
        rows.append(f"| {name} | {metrics['joints']['max_mm']:.6f} | {metrics['vertices']['max_mm']:.6f} |")
    rows += [
        "",
        f"左肘局部旋转 {report['edit_degrees']:.0f}° 后，左腕移动 "
        f"{report['edit_left_wrist_motion_mm']:.3f} mm，皮肤顶点最大位移 {report['edit_skin_max_motion_mm']:.3f} mm。",
        f"负控通过 {sum(case['passed'] for case in negatives.values())}/{len(negatives)}。"
        "本轮校验文件回读、根变换与左肘蒙皮编辑。",
    ]
    (output / "report.md").write_text("\n".join(rows) + "\n", encoding="utf-8")


def main():
    if sys.argv[1:2] in (["furniture-capture"], ["furniture-select"]):
        from .video.furniture_handoff import main as furniture_main
        return furniture_main(sys.argv[1], sys.argv[2:])
    if sys.argv[1:2] == ["asset-export-pose"]:
        from .assets.posed import main as asset_export_pose
        return asset_export_pose(sys.argv[2:])
    if sys.argv[1:2] in (["video-kit"], ["video-import"]):
        from .video.ingest import main as video_main
        return video_main(sys.argv[1], sys.argv[2:])
    if sys.argv[1:2] == ["geometry-handoff"]:
        from .geometry.handoff import main as geometry_handoff
        return geometry_handoff(sys.argv[2:])
    if sys.argv[1:2] == ["camera-assets"]:
        from .camera.media import main as build_camera_assets
        return build_camera_assets(sys.argv[2:])
    if sys.argv[1:2] in (["geometry-fit"], ["geometry-compare"]):
        from .geometry.pilot import main as geometry_main
        return geometry_main(sys.argv[1], sys.argv[2:])
    args = arguments()
    try:
        args.output.mkdir(parents=True, exist_ok=False)
    except OSError as error:
        print(error, file=sys.stderr)
        return 1
    begin = perf_counter()
    jobs = []
    command = [sys.executable, "-B", "-m", "video_guided_pose", *sys.argv[1:]]
    head = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=False)
    write_json(args.output / "protocol.json", {
        "started_utc": datetime.now(timezone.utc).isoformat(), "head": head.stdout.strip(),
        "command": command, "threshold_mm": THRESHOLD_MM, "left_elbow_degrees": EDIT_DEGREES,
        "negative_controls": [*FAULTS, "changed-cad", "missing-template", "unknown-schema"],
    })
    status = "failed"
    try:
        torch.set_num_threads(2)
        if args.command == "asset-roundtrip":
            manifest = build(args.blender, args.body, args.cad, args.template,
                             args.reference_pose, args.output, jobs)
            report = verify(args.blender, manifest, args.cad, args.template, args.output, jobs)
            negatives = negative_controls(args, manifest)
            write_report(args.output, report, negatives)
        else:
            verify(args.blender, args.manifest, args.cad, args.template, args.output, jobs,
                   fault=args.test_fault, preview=not (args.no_preview or args.test_fault))
        status = "pass"
        return 0
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        if isinstance(error, AssetError):
            status = "asset_incompatible"
        elif isinstance(error, ReloadMismatch):
            status = "reload_mismatch"
        if not (args.output / "reload_report.json").exists():
            write_json(args.output / "reload_report.json", {"status": status, "reason": str(error)})
        print(error, file=sys.stderr)
        return 1
    finally:
        write_json(args.output / "run.json", {"command": command, "status": status,
                                             "seconds": perf_counter()-begin, "blender_jobs": jobs})


if __name__ == "__main__":
    raise SystemExit(main())
