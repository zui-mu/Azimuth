"""Select original generated frames with separately verified furniture geometry."""

from collections import Counter
from datetime import datetime, timezone
from fractions import Fraction
import hashlib
import json
from itertools import combinations
from pathlib import Path
import sys
from time import perf_counter

import cv2
import numpy as np

from ..asset_contract import sha256
from ..assets.roundtrip import read_json, write_json
from ..camera.media import checked_run
from ..observations.keypoints import CONFIDENCE_MIN, load_detector


LEGACY_TRACK_SCHEMA = "e2-camera-track/1"
FURNITURE_TRACK_SCHEMA = "azimuth_furniture_orbit_camera_track_v1"
ALIGNMENT_STATUSES = ("consistent", "mismatch", "insufficient_evidence")
MIN_BASELINE_M = .05
CROP_FIELDS = ("crop_left", "crop_right", "crop_top", "crop_bottom")


def probe_media(video, ffprobe, output, tag):
    checked_run([ffprobe, "-v", "error", "-select_streams", "v", "-show_streams",
                 "-show_frames", "-of", "json", video], output, tag, timeout=120)
    document = read_json(output / f"{tag}.log")
    streams, rows = document.get("streams", []), document.get("frames", [])
    if len(streams) != 1 or not rows or any("pts" not in row for row in rows):
        raise ValueError("Expected one video stream and a real presentation timestamp for every frame")
    stream = streams[0]
    display = next((part for owner in (stream, *rows) for part in owner.get("side_data_list", [])
                    if part.get("side_data_type") == "Display Matrix"), {})
    width, height = stream["width"], stream["height"]
    return {
        "width": width, "height": height, "pts": [int(row["pts"]) for row in rows],
        "time_base": stream["time_base"], "avg_frame_rate": stream["avg_frame_rate"],
        "rotation": int(display.get("rotation", stream.get("tags", {}).get("rotate", 0))),
        "display_matrix": display or None,
        "pixel_aspect": stream.get("sample_aspect_ratio"),
        "coded_crop": {key: max(int(owner.get(key, 0)) for owner in (stream, *rows))
                       for key in CROP_FIELDS},
        "frame_geometry_changes": any(
            (row["width"], row["height"]) != (width, height)
            or row.get("sample_aspect_ratio") not in (None, "N/A", "0:1", "1:1")
            for row in rows
        ),
    }


def presentation_times(media):
    base = Fraction(media["time_base"])
    if base <= 0:
        raise ValueError("Video time base must be positive")
    return [pts * base for pts in media["pts"]]


def timeline_issue(source, generated):
    for media in (source, generated):
        if (media["rotation"] or media["display_matrix"] or any(media["coded_crop"].values())
                or media["pixel_aspect"] not in (None, "N/A", "0:1", "1:1")
                or media.get("frame_geometry_changes")):
            return "display_geometry_mismatch"
    if (source["width"], source["height"]) != (generated["width"], generated["height"]):
        return "display_geometry_mismatch"
    source_times = presentation_times(source)
    generated_times = presentation_times(generated)
    for media, times in ((source, source_times), (generated, generated_times)):
        if len(times) < 2:
            return "insufficient_timestamps"
        deltas = [b - a for a, b in zip(times, times[1:])]
        if any(delta <= 0 for delta in deltas):
            return "nonmonotonic_timestamps"
        if any(delta != deltas[0] for delta in deltas):
            return "variable_frame_rate"
        if Fraction(media["avg_frame_rate"]) * deltas[0] != 1:
            return "frame_rate_metadata_mismatch"
    durations = [times[-1] - times[0] + (times[1] - times[0])
                 for times in (source_times, generated_times)]
    if durations[0] != durations[1]:
        return "different_playback_duration"
    return None


def matching_frames(source, generated):
    source_times, generated_times = (presentation_times(media) for media in (source, generated))
    source_indices = {time - source_times[0]: i for i, time in enumerate(source_times)}
    return [(source_indices[time - generated_times[0]], i)
            for i, time in enumerate(generated_times) if time - generated_times[0] in source_indices]


def source_cameras(track, media):
    rows = track["frames"]
    if len(rows) != len(media["pts"]) or len({row["id"] for row in rows}) != len(rows):
        raise ValueError("Camera track frame count or IDs disagree with source video")
    if (track.get("camera_convention", "furniture_to_opencv") not in
            ("furniture_to_opencv", "world_to_camera")
            or track.get("length_unit", "m") not in ("m", "meter")
            or track.get("pixel_origin", "top_left") != "top_left"):
        raise ValueError("Camera track must use metre-native OpenCV extrinsics and top-left pixels")
    cameras = []
    for i, (row, time) in enumerate(zip(rows, presentation_times(media), strict=True)):
        index = row.get("frame_index", i)
        if type(index) is not int or index != i:
            raise ValueError("Camera frame indexes must follow zero-based display order")
        pts, base = row["pts"], row.get("time_base", track.get("time_base"))
        if type(pts) is not int or base is None or Fraction(base) <= 0 or pts * Fraction(base) != time:
            raise ValueError(f"Camera track presentation timestamp disagrees at frame {i}")
        if (row["width"], row["height"]) != (media["width"], media["height"]):
            raise ValueError(f"Camera dimensions disagree with source video at frame {i}")
        k, rotation, translation = (np.asarray(row[key], dtype=float) for key in ("K", "R", "t"))
        if (k.shape != (3, 3) or rotation.shape != (3, 3) or translation.shape != (3,)
                or not all(np.isfinite(a).all() for a in (k, rotation, translation))
                or min(k[0, 0], k[1, 1]) <= 0 or not np.allclose(k[2], [0, 0, 1])
                or not np.allclose(rotation @ rotation.T, np.eye(3), atol=1e-5)
                or not np.isclose(np.linalg.det(rotation), 1, atol=1e-5)
                or np.any(np.asarray(row.get("distortion", [0]), dtype=float) != 0)
                or not np.allclose(row.get("pixel_from_source", np.eye(3)), np.eye(3))):
            raise ValueError(f"Invalid or transformed camera calibration at frame {i}")
        cameras.append({key: row[key] for key in ("id", "width", "height", "K", "R", "t")} |
                       {"frame_index": i, "pts": pts, "time_base": str(Fraction(base))})
    return cameras


def decode_frames(path, media):
    """OpenCV emits display-order frames, paired only after exact FFprobe PTS checks."""
    capture = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG)
    try:
        capture.set(cv2.CAP_PROP_ORIENTATION_AUTO, 0)
        expected_shape = (media["height"], media["width"], 3)
        for i in range(len(media["pts"])):
            ok, image = capture.read()
            if not ok or image.shape != expected_shape:
                raise ValueError(f"Cannot decode {path.name} frame {i} at its probed dimensions")
            yield i, image
        if capture.read()[0]:
            raise ValueError(f"Decoding {path.name} returned more frames than its probed timeline")
    finally:
        capture.release()


def decode_selected(path, media, indices):
    for i, image in decode_frames(path, media):
        if i in indices:
            yield i, image


def assess_person(detection, width, height):
    if detection is None:
        return {"rejection_reason": "person_not_detected"}
    xy, scores, box = (np.asarray(value, dtype=float) for value in detection)
    if (xy.shape != (133, 2) or scores.shape != (133,) or box.shape != (4,)
            or not all(np.isfinite(value).all() for value in (xy, scores, box))):
        raise ValueError("Invalid DWPose output")
    lo, hi = np.maximum(box[:2], 0), np.minimum(box[2:], [width, height])
    if np.any(hi <= lo):
        return {"rejection_reason": "person_box_outside_image"}
    valid = ((scores >= CONFIDENCE_MIN) & (xy >= 0).all(axis=1)
             & (xy < [width, height]).all(axis=1))
    body_count = int(valid[5:17].sum())
    if body_count < 5 or not valid[5:11].any() or not valid[11:17].any():
        return {"rejection_reason": "insufficient_body_landmarks", "valid_body_landmarks": body_count}
    coverage = np.array([valid[:5].any(), valid[17:20].any(), valid[20:23].any()])
    margin = .01 * min(width, height)
    edge_clear = (lo > margin).all() and (hi < np.array([width, height]) - margin).all()
    limb_confidence = np.where(valid[5:17], np.clip(scores[5:17], 0, 1), 0)
    quality = float(.65 * limb_confidence.mean() + .25 * coverage.mean() + .10 * edge_clear)
    return {
        "rejection_reason": None, "quality": quality, "valid_body_landmarks": body_count,
        "head_visible": bool(coverage[0]), "left_foot_visible": bool(coverage[1]),
        "right_foot_visible": bool(coverage[2]), "box_touches_image_edge": not edge_clear,
        "box_xyxy": np.concatenate((lo, hi)).tolist(),
    }


def view_geometry(left, right):
    rotations = [np.asarray(row["R"], dtype=float) for row in (left, right)]
    centers = [-r.T @ row["t"] for r, row in zip(rotations, (left, right), strict=True)]
    rays = [r[2] / np.linalg.norm(r[2]) for r in rotations]
    angle = float(np.rad2deg(np.arccos(np.clip(rays[0] @ rays[1], -1, 1))))
    return angle, float(np.linalg.norm(centers[0] - centers[1]))


def choose_views(candidates, count, min_angle):
    angles = {}
    for i, j in combinations(range(len(candidates)), 2):
        angle, separation = view_geometry(candidates[i]["source_camera"], candidates[j]["source_camera"])
        if separation >= MIN_BASELINE_M and angle >= min_angle:
            angles[i, j] = angles[j, i] = angle
    qualities = [row["body"]["quality"] for row in candidates]
    best, best_rank = [], (0, 0.0)
    for seed in range(len(candidates)):
        selection = [seed]
        while len(selection) < count:
            options = [i for i in range(len(candidates)) if all((i, j) in angles for j in selection)]
            if not options:
                break
            selection.append(max(options, key=lambda i: (
                qualities[i] + .25 * min(angles[i, j] for j in selection) / 180, -i)))
        diversity = min((angles[i, j] for i, j in combinations(selection, 2)), default=0.0)
        rank = (len(selection), float(np.mean([qualities[i] for i in selection])) + .25 * diversity / 180)
        if rank > best_rank:
            best, best_rank = selection, rank
    return sorted((candidates[i] for i in best), key=lambda row: row["generated_frame_index"])


def inspect_frame_alignment(empty_bgr, generated_bgr, person_box):
    from .furniture_alignment import inspect_alignment

    return inspect_alignment(empty_bgr, generated_bgr, person_box)


def select_frames(source: Path, video: Path, output: Path, *, ffprobe: Path, weights: Path,
                  count: int = 3, sample_stride: int = 4, min_view_angle_degrees: float = 8.0):
    """Check paired geometry and rank diverse original RGB frames from a local clip."""
    started = perf_counter()
    start_utc = datetime.now(timezone.utc).isoformat()
    if type(count) is not int or not 1 <= count <= 64:
        raise ValueError("Select between 1 and 64 frames")
    if type(sample_stride) is not int or sample_stride < 1:
        raise ValueError("Sample stride must be a positive integer")
    if not np.isfinite(min_view_angle_degrees) or not 0 < min_view_angle_degrees <= 180:
        raise ValueError("Minimum view angle must be positive and at most 180 degrees")
    source, video, output = (Path(value).resolve() for value in (source, video, output))
    empty, track_path = source / "empty_orbit.mp4", source / "camera_track.json"
    if video.suffix.lower() not in (".mp4", ".mov", ".mkv", ".webm"):
        raise ValueError("Expected the original video container")
    track_data = track_path.read_bytes()
    track = json.loads(track_data)
    track_schema = track.get("schema_version")
    if track_schema not in (LEGACY_TRACK_SCHEMA, FURNITURE_TRACK_SCHEMA):
        raise ValueError("Unsupported source camera track schema")
    empty_hash = sha256(empty)
    track_hash = hashlib.sha256(track_data).hexdigest()
    if track.get("video_sha256") != empty_hash:
        raise ValueError("Source video does not match its camera track checksum")
    receipt_path = source / "handoff.json"
    hashes_field, receipt_label = "files_sha256", "handoff"
    if not receipt_path.exists():
        if track_schema == FURNITURE_TRACK_SCHEMA:
            raise ValueError("handoff.json is required for a furniture orbit camera track")
        receipt_path = source / "pair_manifest.json"
        hashes_field, receipt_label = "source_artifacts", receipt_path.name
        if not receipt_path.is_file():
            raise ValueError("pair_manifest.json is required for a legacy E2 camera track without handoff.json")
    receipt_data = receipt_path.read_bytes()
    receipt = json.loads(receipt_data)
    hashes = receipt.get(hashes_field) if isinstance(receipt, dict) else None
    expected = {"empty_orbit.mp4": empty_hash, "camera_track.json": track_hash}
    if not isinstance(hashes, dict) or any(hashes.get(name) != value for name, value in expected.items()):
        raise ValueError(f"Source video or camera track failed the {receipt_label} checksum")
    receipt_hash = hashlib.sha256(receipt_data).hexdigest()
    uses_legacy_pair = hashes_field == "source_artifacts"
    video_hash = sha256(video)
    output.mkdir(parents=True, exist_ok=False)
    source_media = probe_media(empty, ffprobe, output, "empty_ffprobe")
    generated_media = probe_media(video, ffprobe, output, "generated_ffprobe")
    report = {
        "schema_version": "azimuth-furniture-frame-selection/1",
        "source_video": str(empty), "source_video_sha256": empty_hash,
        "source_track": str(track_path), "source_track_sha256": track_hash,
        "source_track_schema": track_schema,
        "source_handoff_sha256": None if uses_legacy_pair else receipt_hash,
        "source_pair_manifest": str(receipt_path) if uses_legacy_pair else None,
        "source_pair_manifest_sha256": receipt_hash if uses_legacy_pair else None,
        "generated_video": str(video), "generated_video_sha256": video_hash,
        "requested_count": count, "sample_stride": sample_stride,
        "min_view_angle_degrees": min_view_angle_degrees, "min_baseline_m": MIN_BASELINE_M,
        "source_frame_count": len(source_media["pts"]), "generated_frame_count": len(generated_media["pts"]),
        "reconstruction_ready": False, "subject_consistency": "not_checked", "selected": [],
        "command": sys.orig_argv, "started_at_utc": start_utc,
        "source_first_pts": source_media["pts"][0], "source_time_base": source_media["time_base"],
        "generated_first_pts": generated_media["pts"][0], "generated_time_base": generated_media["time_base"],
        "source_avg_frame_rate": source_media["avg_frame_rate"], "generated_avg_frame_rate": generated_media["avg_frame_rate"],
    }
    issue = timeline_issue(source_media, generated_media)
    if issue is not None:
        report.update(status="incompatible_timeline", timeline_issue=issue, elapsed_s=perf_counter() - started)
        write_json(output / "selection.json", report)
        return report
    cameras = source_cameras(track, source_media)
    matches = matching_frames(source_media, generated_media)
    sampled = matches[::sample_stride]
    if sampled[-1] != matches[-1]:
        sampled.append(matches[-1])
    empty_indices, generated_indices = map(set, zip(*sampled, strict=True))
    empty_candidates = decode_selected(empty, source_media, empty_indices)
    generated_candidates = decode_selected(video, generated_media, generated_indices)
    detector, weight_hashes = load_detector(weights)
    checks, verified = [], []
    width, height = generated_media["width"], generated_media["height"]
    generated_base = Fraction(generated_media["time_base"])
    for (source_i, generated_i), (empty_i, empty_bgr), (i, bgr) in zip(
        sampled, empty_candidates, generated_candidates, strict=True
    ):
        if (empty_i, i) != (source_i, generated_i):
            raise ValueError("Decoded frame index disagrees with the matched presentation timestamp")
        body = assess_person(detector.infer(bgr), width, height)
        row = {
            "generated_frame_index": i,
            "generated_pts": generated_media["pts"][i], "generated_time_base": generated_media["time_base"],
            "relative_presentation_time_s": str(
                (generated_media["pts"][i] - generated_media["pts"][0]) * generated_base),
            "source_camera": cameras[source_i], "body": body, "camera_geometry_status": "not_checked",
        }
        if body["rejection_reason"] is None:
            alignment = inspect_frame_alignment(empty_bgr, bgr, body["box_xyxy"])
            status = alignment["status"]
            if status not in ALIGNMENT_STATUSES:
                raise ValueError(f"Unexpected furniture alignment status: {status}")
            row.update(camera_geometry_status=status, alignment=alignment)
            if status == "consistent":
                verified.append(row)
        checks.append(row)

    picked = choose_views(verified, count, min_view_angle_degrees)
    selected_by_index = {row["generated_frame_index"]: row for row in picked}
    if selected_by_index:
        frames_dir = output / "selected"
        frames_dir.mkdir()
        for i, image in decode_selected(video, generated_media, selected_by_index):
            row = selected_by_index[i]
            path = frames_dir / f"frame_{i:06d}.png"
            ok, encoded = cv2.imencode(".png", image)
            if not ok:
                raise ValueError(f"Cannot encode selected RGB frame {i}")
            path.write_bytes(encoded.tobytes())
            row.update(image=path.relative_to(output).as_posix(), image_sha256=sha256(path))
    if (empty_hash != sha256(empty) or video_hash != sha256(video) or track_hash != sha256(track_path)
            or receipt_hash != sha256(receipt_path)):
        raise ValueError("Input video, camera track or source receipt changed during selection")

    counts = Counter(row["camera_geometry_status"] for row in checks)
    report.update(
        status="selected" if len(picked) == count else "insufficient_verified_frames",
        timeline_issue=None, time_mapping="exact_relative_presentation_timestamps",
        detector_weights_sha256=weight_hashes, matched_frame_count=len(matches),
        sampled_frame_count=len(checks), elapsed_s=perf_counter() - started,
        alignment_status_counts={status: counts[status] for status in ALIGNMENT_STATUSES},
        discarded_body_frame_count=counts["not_checked"], frames=checks, selected=picked,
    )
    write_json(output / "selection.json", report)
    return report
