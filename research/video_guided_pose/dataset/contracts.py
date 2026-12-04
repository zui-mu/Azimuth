"""Read-only loaders for the runtime and private supervision partitions."""

from pathlib import Path
import re

import numpy as np

from ..asset_contract import sha256
from ..assets.roundtrip import read_json
from ..camera.track import camera_from_record
from ..observations.keypoints import POINT_NAMES


FIT_IDS = ("source_0024", "source_0054", "source_0084", "source_0114")
HOLDOUT_IDS = ("source_0099", "source_0143")
SPLITS = ("train_seen", "regression_seen")
RUNTIME_FIELDS = {"schema", "pose_id", "cameras", "arrays_sha256", "triangulation_sha256",
                  "initial_sha256", "cad_sha256", "template_sha256", "detector_sha256",
                  "source_rgb_sha256", "camera_track_sha256"}


def validate_lineage(rows):
    seen, ids = set(), set()
    for row in rows:
        key, family = row["pose_id"], row["source_family"]
        if (not re.fullmatch("[a-z0-9_-]+", key) or not family or key in ids or family in seen
                or row["split"] not in SPLITS or row["parent_pose_id"] is not None):
            raise ValueError("Only one independent lineage root may enter the development split")
        seen.add(family)
        ids.add(key)


def validate_runtime(doc):
    if set(doc) != RUNTIME_FIELDS or doc.get("schema") != "azimuth-l4-runtime/1":
        raise ValueError("Unexpected fields in runtime observation manifest")
    if len(doc["cameras"]) != 4 or tuple(row["id"] for row in doc["cameras"]) != FIT_IDS:
        raise ValueError("Wrong calibrated runtime frame order")
    if len(doc["source_rgb_sha256"]) != 4:
        raise ValueError("Wrong calibrated runtime frame hashes")
    for row in doc["cameras"]:
        camera_from_record(row)


def check_hash(path, expected):
    if sha256(path) != expected:
        raise ValueError(f"Hash mismatch for {path}")


def load_observation(path, initial, cad, template):
    path = Path(path)
    doc = read_json(path)
    validate_runtime(doc)
    arrays, triangulation = path.with_suffix(".npz"), path.parent / "triangulation.json"
    for file, key in ((arrays, "arrays_sha256"), (triangulation, "triangulation_sha256"),
                      (initial, "initial_sha256"), (cad, "cad_sha256"), (template, "template_sha256")):
        check_hash(Path(file), doc[key])
    with np.load(arrays, allow_pickle=False) as packet:
        if set(packet.files) != {"uv_px", "confidence", "valid"}:
            raise ValueError("Unexpected arrays in runtime observation package")
        uv, conf, valid = (packet[k] for k in ("uv_px", "confidence", "valid"))
        if (uv.shape != (4, 133, 2) or conf.shape != (4, 133) or valid.shape != conf.shape
                or valid.dtype != bool or not np.isfinite(uv).all() or not np.isfinite(conf).all()
                or not ((conf[valid] > 0.) & (conf[valid] <= 1.)).all()):
            raise ValueError("Invalid runtime detector arrays or mask")
    tri = read_json(triangulation)
    if set(tri) != set(POINT_NAMES):
        raise ValueError("Wrong runtime triangulation point map")
    for row in tri.values():
        point = row["point_m"]
        if point is not None and (np.asarray(point).shape != (3,) or not np.isfinite(point).all()):
            raise ValueError("Invalid metric triangulation point")
        if not set(row["support"]) <= set(FIT_IDS):
            raise ValueError("Non-runtime view in triangulation")
    return doc, dict(uv_px=uv, confidence=conf, valid=valid), tri


def load_supervision(path, expected_pose_id, required_split):
    doc = read_json(path)
    if doc["pose_id"] != expected_pose_id or doc["split"] != required_split:
        raise ValueError("Private supervision pose or split mismatch")
    arrays = path.with_suffix(".npz")
    check_hash(arrays, doc["arrays_sha256"])
    with np.load(arrays, allow_pickle=False) as packet:
        values = {key: packet[key] for key in packet.files}
    for key, shape in (("q", (55, 3)), ("t", (3,)), ("joints", (55, 3)), ("vertices", (10475, 3)),
                       ("uv_px", (6, 12, 2)), ("visible", (6, 12))):
        if values[key].shape != shape or not np.isfinite(values[key]).all():
            raise ValueError(f"Invalid private supervision array {key}")
    return doc, values
