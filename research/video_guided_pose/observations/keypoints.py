"""Bind the paired ideal and frozen-detector observations to calibrated frames."""

import cv2
import numpy as np

from azimuth.body import JOINT_INDEX
from ..asset_contract import sha256
from ..assets.roundtrip import read_json, write_json
from ..camera.media import read_bgr
from ..camera.track import camera_from_record


POINT_NAMES = (
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow", "left_wrist", "right_wrist",
    "left_hip", "right_hip", "left_knee", "right_knee", "left_ankle", "right_ankle",
)
JOINT_IDS = [JOINT_INDEX[name] for name in POINT_NAMES]
INDICES = np.arange(5, 17)
CONFIDENCE_MIN = .30
OBSERVATION_VERSION = "e3-body12/1"
WEIGHT_NAMES = ("yolox_l.onnx", "dw-ll_ucoco_384.onnx")


def ideal_observations(rows, joints):
    xy, visible = [], []
    for row in rows:
        camera = camera_from_record(row)
        projected, depth = map(np.asarray, zip(*(camera.project(p) for p in joints[JOINT_IDS]), strict=True))
        valid = ((depth > .04) & np.isfinite(projected).all(axis=1)
                 & (projected >= 0).all(axis=1) & (projected < [camera.width, camera.height]).all(axis=1))
        xy.append(projected)
        visible.append(valid)
    return np.asarray(xy), np.ones((len(rows), len(JOINT_IDS))), np.asarray(visible)


def load_detector(weights):
    from unified_v1 import manifest as frozen_manifest
    from unified_v1._core.dwpose import DWPose

    contract = read_json(frozen_manifest.PACKAGE / "manifest.json")
    expected = {row["path"].split("/")[-1]: row["sha256"] for row in contract["files"]}
    hashes = {name: sha256(weights / name) for name in WEIGHT_NAMES}
    if any(hashes[name] != expected[name] for name in WEIGHT_NAMES):
        raise ValueError("DWPose weights differ from the frozen manifest")
    return DWPose(weights), hashes


def detect_observations(rows, rgb_folder, detector):
    xy, confidence, masks, raw = [], [], [], []
    for row in rows:
        source = rgb_folder / f"{row['id']}.png"
        result = detector.infer(read_bgr(source))
        if result is None:
            raw.append({"id": row["id"], "image_sha256": sha256(source), "body_detected": False,
                        "uv133_px": None, "scores133": None, "box_xyxy": None})
            xy.append(np.full((len(INDICES), 2), np.nan))
            confidence.append(np.zeros(len(INDICES)))
            masks.append(np.zeros(len(INDICES), dtype=bool))
            continue
        coords, scores, box = (np.asarray(value, dtype=float) for value in result)
        if coords.shape != (133, 2) or scores.shape != (133,) or not all(
            np.isfinite(value).all() for value in (coords, scores, box)
        ):
            raise ValueError(f"Invalid DWPose result at {row['id']}")
        raw.append({"id": row["id"], "image_sha256": sha256(source), "body_detected": True,
                    "uv133_px": coords.tolist(), "scores133": scores.tolist(), "box_xyxy": box.tolist()})
        pixels, scores = coords[INDICES], scores[INDICES]
        xy.append(pixels)
        confidence.append(scores)
        masks.append((scores >= CONFIDENCE_MIN) & (pixels >= 0).all(axis=1)
                     & (pixels < [row["width"], row["height"]]).all(axis=1))
    return (np.asarray(xy), np.asarray(confidence), np.asarray(masks)), raw


def save_observations(output, rows, data, source, *, raw=None, weights=None):
    output.mkdir(parents=True, exist_ok=False)
    xy, confidence, valid = data
    np.savez_compressed(output / "observations.npz", uv_px=xy, confidence=confidence, valid=valid,
                        K=[row["K"] for row in rows], R=[row["R"] for row in rows],
                        t_m=[row["t"] for row in rows])
    path = output / "observations.json"
    write_json(path, {"schema_version": OBSERVATION_VERSION, "source": source, "cameras": rows,
                      "frame_ids": [row["id"] for row in rows], "point_names": POINT_NAMES,
                      "point_map": [dict(name=name, smplx_joint=int(j), dwpose_index=int(i),
                                         detector_point_kind="joint_proxy" if source == "DWPose" else "joint")
                                    for name, j, i in zip(POINT_NAMES, JOINT_IDS, INDICES, strict=True)],
                      "confidence_min": CONFIDENCE_MIN if source == "DWPose" else None,
                      "npz_sha256": sha256(output / "observations.npz"),
                      "raw_detector": raw, "weights_sha256": weights,
                      "detector_framework": f"OpenCV {cv2.__version__} CPU via frozen Unified v1"
                      if source == "DWPose" else None})
    return path


def load_observations(path, *, expected_views=4, camera_reader=camera_from_record):
    metadata = read_json(path)
    rows = metadata["cameras"]
    ids = [row["id"] for row in rows]
    if (metadata["schema_version"] != OBSERVATION_VERSION or metadata["point_names"] != list(POINT_NAMES)
            or metadata["frame_ids"] != ids or len(set(ids)) != expected_views or len(ids) != expected_views):
        raise ValueError("Unexpected observation schema, frames or point order")
    data = path.with_suffix(".npz")
    if sha256(data) != metadata["npz_sha256"]:
        raise ValueError("Observation NPZ hash mismatch")
    cameras = [camera_reader(row) for row in rows]
    with np.load(data, allow_pickle=False) as arrays:
        if any(not np.array_equal(arrays[key], [row[field] for row in rows])
               for key, field in (("K", "K"), ("R", "R"), ("t_m", "t"))):
            raise ValueError("Observation camera arrays disagree with frame manifest")
        xy, confidence, valid = (arrays[key] for key in ("uv_px", "confidence", "valid"))
    shape = (len(rows), len(JOINT_IDS))
    if (valid.shape != shape or valid.dtype != bool or xy.shape != (*shape, 2) or confidence.shape != shape
            or not np.isfinite(xy[valid]).all() or not np.isfinite(confidence[valid]).all()
            or (confidence[valid] <= 0).any()):
        raise ValueError("Invalid observations, confidence or mask")
    return cameras, xy, confidence, valid
