"""Render a metric Z-up furniture OBJ on a calibrated, planner-independent orbit."""

from fractions import Fraction
import itertools
import json
import math
from pathlib import Path
import subprocess

import numpy as np

from azimuth.geometry import look_at

from ..asset_contract import sha256


SCHEMA_VERSION = "azimuth_furniture_orbit_camera_track_v1"
CAMERA_CONVENTION = "furniture_to_opencv"
WORKER = Path(__file__).with_name("blender_furniture_orbit.py")
FRAMING_HEIGHT_M = 1.8
FRAMING_MARGIN_RATIO = .12
GROUND_PENETRATION_TOLERANCE_M = .01


def read_obj_geometry(path: Path):
    """Read the geometric part of a polygon OBJ without changing its XYZ axes."""
    vertices, faces = [], []
    with path.open(encoding="utf-8-sig") as source:
        for number, line in enumerate(source, start=1):
            fields = line.partition("#")[0].split()
            if fields[:1] == ["v"]:
                if len(fields) < 4:
                    raise ValueError(f"Missing XYZ coordinates on OBJ line {number}")
                vertices.append([float(value) for value in fields[1:4]])
            elif fields[:1] == ["f"]:
                if len(fields) < 4:
                    raise ValueError(f"Face needs at least three vertices on OBJ line {number}")
                face = []
                for token in fields[1:]:
                    index = int(token.split("/", 1)[0])
                    if index == 0 or index < -len(vertices):
                        raise ValueError(f"Invalid OBJ vertex index on line {number}")
                    face.append(index - 1 if index > 0 else len(vertices) + index)
                faces.append(tuple(face))
    points = np.asarray(vertices, dtype=float)
    if not len(points) or not faces or not np.isfinite(points).all():
        raise ValueError("OBJ must contain finite XYZ vertices and polygon faces")
    if any(max(face) >= len(points) for face in faces):
        raise ValueError("OBJ face vertex index is outside the vertex array")
    return points, faces


def orbit_requests(
    vertices, frame_count: int, width: int, height: int, *,
    framing_height_m=FRAMING_HEIGHT_M, margin_ratio=FRAMING_MARGIN_RATIO,
):
    """Fit a constant-radius orbit to the CAD width and a floor-relative height."""
    points = np.asarray(vertices, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3 or not len(points) or not np.isfinite(points).all():
        raise ValueError("Expected finite furniture vertices of shape N x 3")
    if frame_count < 4 or width <= 0 or height <= 0 or not 0 < margin_ratio < .5:
        raise ValueError("Invalid orbit frame count, image dimensions or margin")
    if not math.isfinite(framing_height_m) or framing_height_m < 0:
        raise ValueError("framing_height_m must be finite and nonnegative")
    low, high = points.min(axis=0), points.max(axis=0)
    if np.count_nonzero(high > low) < 2:
        raise ValueError("Furniture must span at least two axes")
    if low[2] < -GROUND_PENETRATION_TOLERANCE_M:
        raise ValueError(
            f"Furniture OBJ extends below z=0 (min z={low[2]:.4f} m, tolerance "
            f"{GROUND_PENETRATION_TOLERANCE_M:.3f} m); place it on the metric ground plane"
        )
    if framing_height_m > 0:
        low[2] = min(0., low[2])
        high[2] = max(framing_height_m, high[2])
    corners = np.asarray(list(itertools.product(*zip(low, high, strict=True))), dtype=float)
    aim = (low + high) * .5
    focal = width * 32 / 36
    phase = np.arange(frame_count) * (math.tau / frame_count)
    azimuth = phase + math.radians(58)
    elevation = np.deg2rad(17 + 9 * np.sin(phase))
    directions = np.column_stack((np.cos(elevation) * np.cos(azimuth),
                                  np.cos(elevation) * np.sin(azimuth),
                                  np.sin(elevation)))
    rotations = [look_at("", direction, np.zeros(3)).R for direction in directions]
    image_room = np.array([width, height]) * (.5 - margin_ratio)
    radius = .12
    for rotation in rotations:
        local = (corners - aim) @ rotation.T
        framing_depth = np.max(focal * np.abs(local[:, :2]) / image_room, axis=1)
        # The same radius works throughout the orbit, so there is no radial jitter.
        radius = max(radius, float((np.maximum(framing_depth, .08) - local[:, 2]).max()))
    radius = radius * 1.01 + .001
    return [
        {"id": f"source_{index:04d}", "center": (aim + radius * direction).tolist(),
         "R": rotation.tolist()}
        for index, (direction, rotation) in enumerate(zip(directions, rotations, strict=True))
    ], corners


def decoded_timeline(doc, frame_count: int, fps: int, width: int, height: int):
    (stream,) = doc["streams"]
    if ((stream["width"], stream["height"], stream["codec_name"], stream["pix_fmt"])
            != (width, height, "h264", "yuv420p")
            or Fraction(stream["avg_frame_rate"]) != fps
            or any(item.get("rotation", 0) for item in stream.get("side_data_list", []))):
        raise ValueError("Decoded video format, orientation or rate differs from the capture request")
    time_base = Fraction(stream["time_base"])
    pts = [int(frame["pts"]) for frame in doc["frames"]]
    if len(pts) != frame_count or any(
        point * time_base != Fraction(index, fps) for index, point in enumerate(pts)
    ):
        raise ValueError("Decoded PTS do not match the capture timeline")
    duration = stream.get("duration_ts")
    if duration is not None and int(duration) * time_base != Fraction(frame_count, fps):
        raise ValueError("Decoded duration differs from the capture request")
    return str(time_base), pts


def _run(command, log, timeout):
    with log.open("w", encoding="utf-8") as destination:
        result = subprocess.run([str(arg) for arg in command], stdout=destination,
                                stderr=subprocess.STDOUT, timeout=timeout, check=False)
    if result.returncode:
        raise RuntimeError(f"{command[0]} exited with {result.returncode}. See {log}")


def capture_orbit(
    mesh: Path, output: Path, *, blender: Path, ffmpeg: Path, ffprobe: Path,
    duration_s: float = 6., fps: int = 24, width: int = 1280, height: int = 720,
    framing_height_m: float = FRAMING_HEIGHT_M,
):
    """Render an empty orbit from a metric Z-up OBJ and bind its final encoded PTS."""
    if isinstance(fps, bool) or not isinstance(fps, int) or fps <= 0:
        raise ValueError("fps must be a positive integer")
    count = Fraction(str(duration_s)) * fps
    if count.denominator != 1 or count < 4:
        raise ValueError("duration_s must give a whole number of frames (at least four)")
    if any(isinstance(dim, bool) or not isinstance(dim, int) or dim <= 0 or dim % 2
           for dim in (width, height)):
        raise ValueError("YUV 4:2:0 output requires positive even integer dimensions")
    if not math.isfinite(framing_height_m) or framing_height_m < 0:
        raise ValueError("framing_height_m must be finite and nonnegative")
    mesh, output = Path(mesh).resolve(), Path(output).resolve()
    if mesh.suffix.lower() != ".obj":
        raise ValueError("Use a polygon OBJ in metric Z-up coordinates")
    cad_hash = sha256(mesh)
    output.mkdir(parents=True, exist_ok=False)
    (output / "empty_frames").mkdir()
    request = output / "orbit_request.json"
    request.write_text(json.dumps({"mesh": str(mesh), "width": width, "height": height,
                                   "frame_count": int(count), "fps": fps,
                                   "framing_height_m": framing_height_m}, indent=2),
                       encoding="utf-8")
    receipt_path = output / "blender_receipt.json"
    try:
        _run([blender, "-b", "--factory-startup", "--disable-autoexec", "-t", "8",
              "--python-exit-code", "1", "-P", WORKER, "--", request, output],
             output / "blender.log", 1800)
    except RuntimeError as error:
        if receipt_path.is_file():
            detail = json.loads(receipt_path.read_text(encoding="utf-8")).get("input_error")
            if detail:
                raise ValueError(detail) from error
        raise
    if sha256(mesh) != cad_hash:
        raise ValueError("The input OBJ changed during rendering")
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    frames = receipt["frames"]
    names = [f"source_{index:04d}" for index in range(int(count))]
    if [row["id"] for row in frames] != names:
        raise ValueError("Rendered source frame identities differ from the requested sequence")
    video = output / "empty_orbit.mp4"
    _run([ffmpeg, "-nostdin", "-v", "error", "-framerate", fps, "-start_number", 0,
          "-i", output / "empty_frames" / "source_%04d.png", "-frames:v", int(count), "-an",
          "-c:v", "libx264", "-crf", 16, "-pix_fmt", "yuv420p", "-threads", "4",
          "-video_track_timescale", fps * 1000, "-movflags", "+faststart", video],
         output / "encode.log", 600)
    probe = output / "ffprobe.json"
    _run([ffprobe, "-v", "error", "-select_streams", "v:0", "-show_streams",
          "-show_frames", "-of", "json", video], probe, 600)
    time_base, pts = decoded_timeline(json.loads(probe.read_text(encoding="utf-8")),
                                      int(count), fps, width, height)
    for index, row in enumerate(frames):
        source = output / "empty_frames" / f"{row['id']}.png"
        row.update(frame_index=index, pts=pts[index], time_base=time_base,
                   relative_rgb=source.relative_to(output).as_posix(), source_sha256=sha256(source),
                   pixel_from_source=np.eye(3).tolist())
    track = {
        "schema_version": SCHEMA_VERSION, "camera_convention": CAMERA_CONVENTION,
        "length_unit": "meter", "up_axis": "Z", "pixel_origin": "top_left",
        "duration_s": float(Fraction(int(count), fps)), "fps": fps, "time_base": time_base,
        "width": width, "height": height, "cad_sha256": cad_hash,
        "video_sha256": sha256(video), "frames": frames, "framing": receipt["framing"],
        "blender_version": receipt["blender_version"],
    }
    (output / "camera_track.json").write_text(json.dumps(track, indent=2, allow_nan=False),
                                              encoding="utf-8")
    return track
