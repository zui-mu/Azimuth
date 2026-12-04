"""Public CLI for furniture-only capture and local video-to-video handoff."""

import argparse
from pathlib import Path
import shutil
import subprocess
import sys

from ..asset_contract import sha256
from ..assets.roundtrip import write_json


def add_executable(parser, name):
    executable = shutil.which(name)
    parser.add_argument(f"--{name}", type=Path, default=Path(executable) if executable else None,
                        required=executable is None, help=f"Path to {name} (defaults to PATH)")


def record_handoff(output, mesh, argv):
    prompt = output / "PROMPT.md"
    shutil.copyfile(Path(__file__).with_name("FURNITURE_PROMPT.md"), prompt)
    write_json(output / "handoff.json", {
        "schema": "azimuth-furniture-video-handoff/1",
        "mesh_sha256": sha256(mesh),
        "files_sha256": {name: sha256(output / name)
                         for name in ("empty_orbit.mp4", "camera_track.json", "PROMPT.md")},
        "command": [sys.executable, "-B", "-m", "video_guided_pose", "furniture-capture", *argv],
    })


def main(command, argv):
    capture = command == "furniture-capture"
    parser = argparse.ArgumentParser(
        prog=f"python -m video_guided_pose {command}",
        description=("Render one calibrated orbit and prepare the local MP4 handoff." if capture else
                     "Select visible-person views from the returned video and look up source cameras."))
    parser.add_argument("--output", required=True, type=Path, help="Fresh output directory")
    add_executable(parser, "ffprobe")
    if capture:
        parser.add_argument("--mesh", type=Path, required=True, help="Furniture OBJ in metres, Z up")
        parser.add_argument("--framing-height-m", type=float, default=1.8,
                            help="Vertical space above the floor to include in metres (0 for CAD bounds)")
        add_executable(parser, "blender")
        add_executable(parser, "ffmpeg")
    else:
        parser.add_argument("--source", type=Path, required=True, help="Calibrated empty-video directory")
        parser.add_argument("--video", type=Path, required=True, help="Original returned video")
        parser.add_argument("--weights", type=Path, required=True, help="Frozen DWPose/YOLOX assets directory")
        parser.add_argument("--sample-stride", type=int, default=4,
                            help="Evaluate every Nth common timestamp (use 1 for every match)")
        parser.add_argument("--count", type=int, default=3, help="Requested distinct viewpoints")
    args = parser.parse_args(argv)
    values = {k: v.resolve() if isinstance(v, Path) else v for k, v in vars(args).items()}
    try:
        if capture:
            from ..camera.furniture_orbit import capture_orbit
            capture_orbit(**values)
            record_handoff(values["output"], values["mesh"], argv)
            print(values["output"] / "empty_orbit.mp4")
            return 0
        from .furniture_frames import select_frames
        selection = select_frames(**values)
        print(f"{selection['status']}  {values['output'] / 'selection.json'}")
        return 0 if selection["status"] == "selected" else 2
    except (ValueError, OSError, subprocess.SubprocessError, RuntimeError) as error:
        print(error, file=sys.stderr)
        return 1
