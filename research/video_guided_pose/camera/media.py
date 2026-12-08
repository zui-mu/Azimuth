"""Build and audit the E2 calibrated media package."""

import argparse
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path
import shutil
import subprocess
import sys
from time import perf_counter

import cv2
import numpy as np
import torch

from azimuth.body import BodyModel, MODEL_TO_CHAIR
from ..asset_contract import check_identity, sha256, validate_manifest
from ..assets.roundtrip import forward, read_json, read_table_obj, write_json
from .track import (
    FPS, HEIGHT, PLANNER_PIN, STOPS, WIDTH, camera_from_record, check_frame_times, planner_anchors,
    track_requests, verify_cad_witness, wide_camera,
)


WORKER = Path(__file__).with_name("blender_frames.py")


def checked_run(command, output, stage, timeout=1800, *, cwd=None, env=None):
    start = perf_counter()
    with (output / f"{stage}.log").open("w", encoding="utf-8") as stream:
        result = subprocess.run(list(map(str, command)), stdout=stream, stderr=subprocess.STDOUT,
                                check=False, timeout=timeout, cwd=cwd, env=env)
    write_json(output / f"{stage}_run.json", {"command": list(map(str, command)),
                                            "exit_code": result.returncode, "seconds": perf_counter()-start})
    if result.returncode:
        raise RuntimeError(f"{stage} failed ({result.returncode}), see {output / (stage + '.log')}")


def render_worker(blender, action, config, output):
    path = output / "blender_request.json"
    write_json(path, config)
    checked_run([blender, "-b", "--factory-startup", "--disable-autoexec", "-t", "8",
                 "--python-exit-code", "1", "-P", WORKER, "--", action, path, output],
                output, "blender")
    return read_json(output / "blender_receipt.json")


def require_inputs(manifest_path, cad, template):
    manifest = validate_manifest(read_json(manifest_path))
    for key, path in (("cad", cad), ("template", template),
                      ("body", manifest_path.parent / manifest["assets"]["body"]["filename"])):
        check_identity(path, manifest["assets"][key])
    return manifest


def standing_reference(template, target, first, output):
    body = BodyModel(template)
    q = np.zeros((55, 3), dtype=np.float32)
    q[16, 2], q[17, 2] = np.deg2rad([-65., 65.])
    initial = forward(body, q, np.zeros(3, dtype=np.float32), np.eye(4))["vertices"]
    right = first.R[0].copy()
    right[2] = 0.
    right /= np.linalg.norm(right)
    placement = target + right * 1.18
    placement[2] = -initial[:, 2].min()
    shift = (MODEL_TO_CHAIR.T @ placement).astype(np.float32)
    placed = forward(body, q, shift, np.eye(4))["vertices"]
    destination = output / "standing_reference.npz"
    np.savez_compressed(destination, vertices=placed, faces=body.faces, q_native=q, t_native_m=shift)
    return destination, placed, placement


def read_bgr(path, *, width=WIDTH, height=HEIGHT):
    # imdecode supports Windows paths containing non-ASCII characters.
    frame = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if frame is None or frame.shape != (height, width, 3):
        raise ValueError(f"Unexpected image dimensions at {path}")
    return frame


def table_mask(frame):
    blue, green, red = frame.astype(np.float32).transpose(2, 0, 1)
    mask = (blue - red > 48.) & (blue - green > 24.)
    if mask.sum() < 1000:
        raise ValueError("Missing blue table in the calibration render")
    return mask


def edge_distance(source, decoded):
    def edge(mask):
        return mask & ~cv2.erode(mask.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)

    a, b = edge(source), edge(decoded)
    return float(max(cv2.distanceTransform((~a).astype(np.uint8), cv2.DIST_L2, 0)[b].max(),
                     cv2.distanceTransform((~b).astype(np.uint8), cv2.DIST_L2, 0)[a].max()))


def encode_frames(ffmpeg, ffprobe, output, frames):
    video = output / "empty_orbit.mp4"
    checked_run([ffmpeg, "-nostdin", "-v", "error", "-framerate", FPS,
                 "-i", output / "empty_frames" / "source_%04d.png", "-an", "-c:v", "libx264rgb",
                 "-crf", "0", "-pix_fmt", "rgb24", "-video_track_timescale", "24000",
                 "-movflags", "+faststart", video], output, "encode")
    # Store the raw probe JSON separately from application metadata.
    checked_run([ffprobe, "-v", "error", "-select_streams", "v:0", "-show_streams", "-show_frames",
                 "-of", "json", video], output, "ffprobe")
    raw = read_json(output / "ffprobe.log")
    stream, = raw["streams"]
    if ((stream["width"], stream["height"], stream["codec_name"]) != (WIDTH, HEIGHT, "h264")
            or Fraction(stream["avg_frame_rate"]) != FPS
            or any("rotation" in item and item["rotation"] for item in stream.get("side_data_list", []))):
        raise ValueError("Decoded stream changed the format or display orientation")
    time_base = Fraction(stream["time_base"])
    pts = check_frame_times([f["pts"] for f in raw["frames"]], time_base, len(frames))
    cap = cv2.VideoCapture(str(video))
    measurements = []
    try:
        for i, row in enumerate(frames):
            source = output / "empty_frames" / f"{row['id']}.png"
            ok, image = cap.read()
            if not ok or image.shape != (HEIGHT, WIDTH, 3):
                raise ValueError(f"Video decode failed at {row['id']}")
            deviation = edge_distance(table_mask(read_bgr(source)), table_mask(image))
            measurements.append(deviation)
            row.update(pts=pts[i], source_frame_id=row["id"], time_base=str(time_base),
                       relative_rgb=source.relative_to(output).as_posix(), source_sha256=sha256(source),
                       pixel_from_source=np.eye(3).tolist(), encoded_edge_max_px=deviation)
            camera_from_record(row)
        if cap.read()[0]:
            raise ValueError("Decoder returned extra frames")
    finally:
        cap.release()
    return video, measurements


def verify_motion(frames):
    rotations = np.array([row["R"] for row in frames])
    centers = np.array([-r.T @ row["t"] for r, row in zip(rotations, frames, strict=True)])
    step = float(np.linalg.norm(np.diff(centers, axis=0), axis=1).max())
    delta = rotations[1:] @ rotations[:-1].transpose(0, 2, 1)
    turn = float(np.rad2deg(np.arccos(np.clip((np.trace(delta, axis1=1, axis2=2) - 1)/2, -1, 1))).max())
    if step > .28 or turn > 8.:
        raise ValueError(f"Unexpected camera jump: {step:.3f} m, {turn:.2f} degrees")
    return {"max_step_m": step, "max_turn_degrees": turn}


def main(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("manifest", "cad", "template", "planner-output", "blender", "ffmpeg", "ffprobe", "output"):
        parser.add_argument("--" + key, type=lambda value: Path(value).resolve(), required=True)
    args = parser.parse_args(argv)
    torch.set_num_threads(2)
    cv2.setNumThreads(2)
    output = args.output
    output.mkdir(parents=True, exist_ok=False)
    (output / "empty_frames").mkdir()
    write_json(output / "protocol.json", {"command": [sys.executable, "-B", "-m", "video_guided_pose",
                                                     "camera-assets", *argv],
                "utc": datetime.now(timezone.utc).isoformat(), "fps": FPS, "stops": STOPS,
                "planner_pin": PLANNER_PIN, "seed": 17, "pixel_gate": .02, "encoded_edge_gate": 2.})
    manifest = require_inputs(args.manifest, args.cad, args.template)
    cad_vertices, cad_faces = read_table_obj(args.cad)
    mesh = output / "cad.npz"
    np.savez_compressed(mesh, vertices=cad_vertices, faces=cad_faces)
    files = {key: args.planner_output / name for key, name in
             (("request", "request.json"), ("rig", "cameras.json"), ("path", "camera_path.json"))}
    request, rig, route = (read_json(files[key]) for key in ("request", "rig", "path"))
    for field, points in (("minimum", cad_vertices.min(0)), ("maximum", cad_vertices.max(0))):
        if not np.allclose(request["target"][field], points, rtol=0, atol=2e-6):
            raise ValueError("Planner used a different furniture envelope")
    cameras = planner_anchors(request, rig, route)
    archived = output / "planner"
    archived.mkdir()
    for path in files.values():
        shutil.copyfile(path, archived / path.name)
    target = (cad_vertices.min(0) + cad_vertices.max(0)) / 2
    standing, body_vertices, placement = standing_reference(args.template, target, cameras[0], output)
    center = wide_camera(cameras[0], np.vstack((cad_vertices, body_vertices)), target)
    focus_height, = request["candidates"]["focus_heights_above_floor_m"]
    aim = [*target[:2], focus_height]
    capture = render_worker(args.blender, "capture", {"cad_mesh": str(mesh), "standing": str(standing),
                            "frames": track_requests(cameras, route, center, aim)}, output)
    frames = capture["frames"]
    if [row["id"] for row in frames] != [f"source_{i:04d}" for i in range(STOPS[-1]+1)]:
        raise ValueError("Blender produced an unexpected frame ordering")
    motion = verify_motion(frames)
    video, edges = encode_frames(args.ffmpeg, args.ffprobe, output, frames)
    rgb = output / "scale_reference.png"
    empty = read_bgr(output / frames[0]["relative_rgb"])
    scale = read_bgr(rgb)
    source_table, scale_table = table_mask(empty), table_mask(scale)
    common = source_table & scale_table
    scale_rgb_p99 = float(np.percentile(np.abs(empty[common].astype(int)-scale[common]), 99))
    scale_overlap = float(common.sum() / source_table.sum())
    errors = [verify_cad_witness(row, cad_vertices) for row in frames]
    result = {"status": "pass" if max(edges) <= 2. and scale_overlap >= .98 and scale_rgb_p99 <= 2. else "fail",
              "frame_count": len(frames), "fps": FPS, "encoded_profile": "H.264 lossless RGB",
              "projection_max_px": max(errors),
              "decoded_cad_edge_max_px": max(edges), "scale_table_overlap": scale_overlap,
              "scale_table_rgb_p99": scale_rgb_p99, **motion}
    write_json(output / "camera_track.json", {"schema_version": "e2-camera-track/1",
              "asset_manifest_sha256": sha256(args.manifest), "cad_sha256": manifest["assets"]["cad"]["sha256"],
              "template_sha256": manifest["assets"]["template"]["sha256"], "fps": FPS,
              "blender_version": capture["blender_version"], "camera_convention": "furniture_to_opencv",
              "length_unit": "m", "pixel_origin": "top_left", "planner_commit": PLANNER_PIN,
              "planner_inputs_sha256": {key: sha256(path) for key, path in files.items()},
              "video_sha256": sha256(video), "scale_reference_sha256": sha256(rgb),
              "scale_reference_frame_id": frames[0]["id"], "reference_translation_furniture_m": placement.tolist(),
              "standing_reference_sha256": sha256(standing), "standing_surface_min_z_m": float(body_vertices[:, 2].min()),
              "reference_uniform_scale": 1.,
              "stop_frame_ids": [frames[i]["id"] for i in STOPS], "frames": frames})
    write_json(output / "e2_verification.json", result)
    print(result)
    return 0 if result["status"] == "pass" else 1
