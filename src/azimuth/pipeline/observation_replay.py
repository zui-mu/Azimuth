"""Replay sealed e3-body12/1 observations. No detector, fit or scoring inputs."""
import argparse
from io import BytesIO
import json
from pathlib import Path

import numpy as np

from azimuth.camera.calibration import load_calibrated_view_set
from azimuth.perception.observations import RawObservations, digest
from azimuth.pipeline.observation_source import _read, research_output
from azimuth.reconstruction.landmarks import BODY, VERSION, mapping
from azimuth.reconstruction.observations import Observations
from azimuth.reconstruction.triangulation import triangulate


def _keys(record, required):
    if not isinstance(record, dict) or set(record) != set(required.split()):
        raise ValueError(f"expected only {required}")


def load_raw(job, *, source_sha256=None):
    if not source_sha256 or "source" not in job:
        raise ValueError("unverified source: independent pin required")
    _keys(job, "metadata metadata_sha256 rgb_root rgb rgb_sha256 masks source")
    source = job["source"]
    _keys(source, "schema archive views metadata rgb native H slots masks included cad surfaces template")
    if (source["schema"] != "sealed-body12/1" or digest(source) != source_sha256
            or job["metadata_sha256"] != source["metadata"] or job["rgb_sha256"] != source["rgb"]):
        raise ValueError("unverified source or cross-pose mismatch")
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
    transforms = np.asarray(source["H"], dtype=float)
    work = not np.all(transforms == np.eye(3))
    for camera, image, native, h in zip(meta["cameras"], job["rgb"], source["native"], transforms, strict=True):
        _keys(native, "id width height K R t")
        if (set(camera) - set(native) - {"capture", "pixel_from_source", "image", "distortion"}
                or any(camera.get("distortion", ())) or not np.array_equal(camera["pixel_from_source"], np.eye(3))
                or any(camera[k] != native[k] for k in ("id", "R", "t"))
                or not np.array_equal(h, np.diag([h[0, 0], h[1, 1], 1.]))
                or min(h.diagonal()) <= 0
                or not np.allclose(h @ native["K"], camera["K"], rtol=0., atol=1e-10)
                or not np.array_equal(np.ceil(h.diagonal()[:2] * [native["width"], native["height"]]),
                                      [camera["width"], camera["height"]])):
            raise ValueError("native/work canvas mismatch")
        if Path(image).stem != camera["id"]:
            raise ValueError("RGB camera binding mismatch")
        records.append(dict(native, image=image))
    views = load_calibrated_view_set(job["rgb_root"], records, require_count=3,
                                     require_furniture=True, require_rectified=True)
    if job["rgb_sha256"] != [v.file_sha256 for v in views]:
        raise ValueError("RGB checksum mismatch")
    payload = _read(Path(job["metadata"]).with_suffix(".npz"), meta["npz_sha256"])
    with np.load(BytesIO(payload), allow_pickle=False) as data:
        if sorted(data.files) != sorted("uv_px confidence valid K R t_m".split()):
            raise ValueError("unexpected NPZ fields")
        for field, key in (("K", "K"), ("R", "R"), ("t_m", "t")):
            if not np.array_equal(data[field], [r[key] for r in meta["cameras"]]):
                raise ValueError("NPZ camera mismatch")
        uv, confidence, valid = data["uv_px"], data["confidence"], data["valid"]
    slots = source["slots"]
    if len(slots) != 3 or any(len(row) != len(BODY) for row in slots):
        raise ValueError("missing sealed detector slots")
    for i, row in enumerate(slots):
        for j, (pixel, score, flag) in enumerate(row):
            if (flag != valid[i, j] or (score or 0.) != confidence[i, j]
                    or not np.array_equal(pixel if pixel is not None else [np.nan]*2, uv[i, j], equal_nan=True)):
                raise ValueError("observations differ from sealed detector slots")
    sizes = np.array([[v["width"], v["height"]] for v in meta["cameras"]])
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
        mapping_version=VERSION, confidence_min=.30, pixel_space="work" if work else "native",
        pixel_from_source=transforms, work_intrinsics=[r["K"] for r in meta["cameras"]],
        uv_px=uv, raw_confidence=confidence, valid=valid, reasons=reasons.tolist())


def replay(job, *, profile, source_sha256=None):
    raw = load_raw(job, source_sha256=source_sha256)
    obs = Observations.raw_a(raw)
    return dict(source_sha256=source_sha256, source="archived-e3-body12/1", metadata_sha256=job["metadata_sha256"],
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
    parser.add_argument("--source-sha256", required=True)
    parser.add_argument("--project-root", type=Path, required=True)
    args = parser.parse_args()
    output = research_output(args.project_root, args.output)
    result = replay(json.loads(args.job.read_text(encoding="utf-8")), profile=args.profile,
                    source_sha256=args.source_sha256)
    output = research_output(args.project_root, output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as file:
        json.dump(result, file, allow_nan=False, indent=2)


if __name__ == "__main__":
    main()
