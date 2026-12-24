"""Course demonstration. All inference is owned by main.py."""
import argparse
import json
import time
import uuid
from pathlib import Path

from main import CASES, COURSE_ROOT, main

EXTRA = ("improve", "switch", "failure")


def demo(argv=None):
    parser = argparse.ArgumentParser(description="Azimuth 标定三图交互重建")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--case", choices=CASES + EXTRA)
    group.add_argument("--views", type=Path)
    parser.add_argument("--furniture", type=Path)
    parser.add_argument("--candidate", choices=("A", "D300", "P3"), default="P3")
    parser.add_argument("--blender", action="store_true")
    parser.add_argument("--blender-path", type=Path)
    opt = parser.parse_args(argv)
    if bool(opt.views) != bool(opt.furniture):
        parser.error("自定义输入须同时提供 --views 和 --furniture")
    args = ["--candidate", opt.candidate]
    if opt.case in CASES:
        args += ["--case", opt.case]
    else:
        if opt.case:
            folder = COURSE_ROOT / "examples" / "public" / opt.case
            opt.views = folder / "views"
            opt.furniture = folder / "furniture.json"
        if not opt.views.is_dir() or not opt.furniture.is_file():
            parser.error("缺少三图目录或家具描述，请检查公开案例是否已安装")
        args += ["--views", str(opt.views.resolve()), "--furniture", str(opt.furniture.resolve())]
    if opt.blender or opt.blender_path:
        from azimuth.presentation.blender_export import find_blender
        try:
            args += ["--export-blender", "--blender", str(find_blender(opt.blender_path).resolve())]
        except ValueError as exc:
            parser.error(str(exc))
    out = COURSE_ROOT / "results" / f"{opt.case or 'custom'}-{opt.candidate}-{uuid.uuid4().hex[:12]}"
    started = time.monotonic()
    print(f"{opt.candidate} · obstacle_v5 · {out}", flush=True)
    status = main(args + ["--output", str(out)])
    if not status:
        run = json.loads((out / "run.json").read_bytes())
        print(f"运行成功 {time.monotonic()-started:.2f}s · {out / 'report.html'}")
        print("最终候选", run["candidate"].get("post", opt.candidate))
        print("几何检查见 metrics.json · 独立评分未执行 · 完整物理未认证")
    return status


if __name__ == "__main__":
    raise SystemExit(demo())
