"""Replay sealed e3-body12/1 observations. No detector, fit or scoring inputs."""
import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import numpy as np

from azimuth.camera.calibration import load_calibrated_view_set
from azimuth.perception.observations import RawObservations, digest
from azimuth.reconstruction.landmarks import BODY, VERSION, mapping
from azimuth.reconstruction.observations import Observations
from azimuth.reconstruction.triangulation import triangulate


def _keys(record, required):
    if not isinstance(record, dict) or set(record) != set(required.split()):
        raise ValueError(f"expected only {required}")


def _read(path, expected):
    payload = Path(path).read_bytes()
    if sha256(payload).hexdigest() != expected:
        raise ValueError("archive SHA-256 mismatch")
    return payload


def load_raw(job):
    _keys(job, "metadata metadata_sha256 rgb_root rgb rgb_sha256")
    meta = json.loads(_read(job["metadata"], job["metadata_sha256"]))
    _keys(meta, "schema_version source cameras frame_ids point_names point_map confidence_min "
                "npz_sha256 raw_detector weights_sha256 detector_framework")
    points = mapping("pilot")
    expected = [dict(name=p.name, smplx_joint=p.native_index, dwpose_index=p.source_index,
                     detector_point_kind=p.kind) for p in points]
    if (meta["schema_version"] != "e3-body12/1" or meta["source"] != "DWPose"
            or meta["point_names"] != list(BODY) or meta["point_map"] != expected
            or meta["confidence_min"] != .30 or meta["raw_detector"] is not None
            or set(meta["weights_sha256"]) != {"dw-ll_ucoco_384.onnx", "yolox_l.onnx"}
            or not meta["detector_framework"]):
        raise ValueError("incompatible body12 provenance or landmark map")
    records = []
    for camera, image in zip(meta["cameras"], job["rgb"], strict=True):
        _keys(camera, "id width height K R t pixel_from_source")
        if Path(image).stem != camera["id"]:
            raise ValueError("RGB camera binding mismatch")
        records.append(dict(camera, image=image))
    views = load_calibrated_view_set(job["rgb_root"], records, require_count=3,
                                     require_furniture=True, require_rectified=True)
    if job["rgb_sha256"] != [v.file_sha256 for v in views]:
        raise ValueError("RGB checksum mismatch")
    payload = _read(Path(job["metadata"]).with_suffix(".npz"), meta["npz_sha256"])
    with np.load(BytesIO(payload), allow_pickle=False) as data:
        if sorted(data.files) != sorted("uv_px confidence valid K R t_m".split()):
            raise ValueError("unexpected NPZ fields")
        for field, key in (("K", "K"), ("R", "R"), ("t_m", "t")):
            if not np.array_equal(data[field], [r[key] for r in records]):
                raise ValueError("NPZ camera mismatch")
        uv, confidence, valid = data["uv_px"], data["confidence"], data["valid"]
    sizes = np.array([[v.width, v.height] for v in views])
    inside = ((uv >= 0) & (uv < sizes[:, None])).all(axis=-1)
    if not np.array_equal(valid, inside & (confidence >= .30)):
        raise ValueError("mask mismatch")
    reasons = np.where(valid, "", np.where(inside, "below_threshold", "outside_or_missing"))
    return RawObservations(
        views=views, camera_ids=meta["frame_ids"], names=BODY,
        source_indices=tuple(p.source_index for p in points), sides=tuple(p.side for p in points),
        detector_version=meta["source"] + "/" + meta["detector_framework"],
        weights_sha256=meta["weights_sha256"].items(),
        preprocess_sha256=digest(meta["schema_version"], job["metadata_sha256"], meta["npz_sha256"]),
        mapping_version=VERSION, confidence_min=.30, pixel_space="native",
        pixel_from_source=np.array([r["pixel_from_source"] for r in records]),
        uv_px=uv, raw_confidence=confidence, valid=valid, reasons=reasons.tolist())


def replay(job, *, profile):
    raw = load_raw(job)
    obs = Observations.raw_a(raw)
    return dict(source="archived-e3-body12/1", metadata_sha256=job["metadata_sha256"],
                weights=dict(raw.weights_sha256), images=job["rgb_sha256"], camera_ids=raw.camera_ids,
                sides=raw.sides, source_indices=raw.source_indices,
                image_key=raw.image_key, raw_key=raw.key, mapping=raw.mapping_version,
                slots=raw.valid.size, valid=int(raw.valid.sum()), reasons=raw.reasons,
                **triangulate(obs, profile=profile))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--profile", choices=("pilot_g1", "geometry", "reconstruct"), required=True)
    args = parser.parse_args()
    result = replay(json.loads(args.job.read_text(encoding="utf-8")), profile=args.profile)
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(result, file, allow_nan=False, indent=2)


if __name__ == "__main__":
    main()
