"""Identity boundaries for the four-furniture L5 research protocol."""

from collections import Counter
from hashlib import sha256 as hash_bytes
import json
from pathlib import Path
import re

import numpy as np

from ..asset_contract import sha256
from ..assets.roundtrip import read_json, read_table_obj
from ..camera.track import camera_from_record
from ..observations.keypoints import POINT_NAMES
from .contracts import check_hash


CAD_QUOTAS = {
    "table_variant": {"train": 8, "validation": 2},
    "chair_side_panel_arm_dev": {"train": 6, "validation": 2},
    "bench_variant": {"train": 6, "validation": 2},
    "l5_sofa_holdout": {"independent": 6},
}
READY = {"fit", "sealed_fit"}
RUNTIME_SCHEMA = "azimuth-l5-runtime/2"
RUNTIME_FIELDS = {"schema", "pose_id", "furniture_id", "fit_ids", "cameras", "camera_sha256",
                  "rgb_sha256", "cad_sha256", "surface_sha256", "template_sha256",
                  "arrays_sha256", "triangulation_sha256", "initial_sha256", "detector_sha256"}


def digest(value):
    return hash_bytes(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
                      .encode("utf-8")).hexdigest()


def hex_sha(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def lock_cameras(cameras, image_hashes, cad_sha):
    ids = [r["id"] for r in cameras]
    result = dict(fit_ids=ids[:4], score_ids=ids[4:], cameras=cameras, rgb_sha256=image_hashes,
                  cad_sha256=cad_sha)
    result["camera_sha256"] = digest(dict(cameras=cameras, cad_sha256=cad_sha, rgb_sha256=image_hashes))
    validate_camera_lock(result)
    return result


def validate_camera_lock(doc):
    ids = [r["id"] for r in doc["cameras"]]
    if (len(ids) != 6 or len(set(ids)) != 6 or ids != doc["fit_ids"] + doc["score_ids"]
            or len(doc["fit_ids"]) != 4 or len(doc["score_ids"]) != 2):
        raise ValueError("Invalid calibrated fit and score frame roles")
    verify_camera_digest(doc, len(ids))


def verify_camera_digest(doc, count, *, camera_reader=camera_from_record):
    hashes = doc["rgb_sha256"]
    if len(hashes) != count or not all(hex_sha(s) for s in hashes) or not hex_sha(doc["cad_sha256"]):
        raise ValueError("Invalid per-frame or CAD hashes")
    if digest({k: doc[k] for k in ("cameras", "cad_sha256", "rgb_sha256")}) != doc["camera_sha256"]:
        raise ValueError("Invalid camera and CAD binding hash")
    for row in doc["cameras"]:
        camera_reader(row)


def check_partition(cases):
    families, ids, fingerprints = set(), set(), set()
    ready = Counter()
    counts = Counter()
    registered = Counter()
    for case in cases:
        ident, group, role = (case[k] for k in ("pose_id", "furniture_id", "split"))
        family, fingerprint = case["source_family"], case["pose_fingerprint"]
        if role not in CAD_QUOTAS.get(group, {}):
            raise ValueError(f"Invalid L5 split for {group}: {role}")
        if case["seen"] and role != "train":
            raise ValueError("Previously seen samples only belong on the training side")
        if (not family or family in families or not re.fullmatch("[a-z0-9_-]+", ident)
                or ident in ids or not hex_sha(fingerprint) or fingerprint in fingerprints
                or case.get("parent_pose_id") is not None):
            raise ValueError(f"Duplicate or dependent L5 lineage for {ident}")
        families.add(family)
        ids.add(ident)
        fingerprints.add(fingerprint)
        registered[role] += 1
        if case.get("fit_status") in READY and case.get("source_certificate_status") in ("pass","sealed_pass"):
            counts[group, role] += 1
            ready[role] += 1
    by_cad, targets = {}, Counter()
    for cad, quota in CAD_QUOTAS.items():
        by_cad[cad] = {}
        for role, target in quota.items():
            targets[role] += target
            valid = counts[cad, role]
            by_cad[cad][role] = dict(target=target, ready=valid, missing=max(0, target-valid))
    return dict(targets=dict(targets), ready={s: ready[s] for s in targets},
                registered={s: registered[s] for s in targets}, by_cad=by_cad,
                pass_gate=all(counts[cad, role] == size for cad, q in CAD_QUOTAS.items()
                              for role, size in q.items()) and sum(registered.values()) == 32)


def surface_regions(cad, path):
    doc = read_json(path)
    if doc["cad_sha256"] != sha256(cad) or doc["units"] != "m" or doc["ground_z_m"] != 0:
        raise ValueError("Surface map belongs to a different registered CAD")
    vertices, faces = read_table_obj(cad)
    regions = doc["regions"]
    if not regions or any(not ids or len(ids) != len(set(ids)) or
                          any(type(i) is not int or i < 0 or i >= len(faces) for i in ids)
                          for ids in regions.values()):
        raise ValueError("Invalid original finite-surface triangle indices")
    return vertices, faces, regions


def load_runtime(path, initial, cad, surfaces, template):
    path = Path(path)
    doc = read_json(path)
    if set(doc) != RUNTIME_FIELDS or doc["schema"] != RUNTIME_SCHEMA:
        raise ValueError("Invalid L5 runtime fields")
    ids = [row["id"] for row in doc["cameras"]]
    if ids != doc["fit_ids"] or len(ids) != 4 or len(set(ids)) != 4:
        raise ValueError("Invalid L5 fit frame order")
    verify_camera_digest(doc, 4)
    for file, field in ((cad, "cad_sha256"), (surfaces, "surface_sha256"), (template, "template_sha256"),
                        (initial, "initial_sha256"), (path.with_suffix(".npz"), "arrays_sha256"),
                        (path.parent/"triangulation.json", "triangulation_sha256")):
        check_hash(file, doc[field])
    surface_regions(cad, surfaces)
    with np.load(path.with_suffix(".npz"), allow_pickle=False) as packet:
        if set(packet.files) != {"uv_px", "confidence", "valid"}:
            raise ValueError("Unexpected arrays in L5 runtime package")
        uv, conf, valid = (packet[k] for k in ("uv_px", "confidence", "valid"))
        if (uv.shape != (4, 133, 2) or conf.shape != (4, 133) or valid.shape != conf.shape
                or valid.dtype != bool or not np.isfinite(uv).all() or not np.isfinite(conf).all()
                or not ((conf[valid] > 0) & (conf[valid] <= 1)).all()):
            raise ValueError("Invalid L5 runtime observations")
    tri = read_json(path.parent/"triangulation.json")
    if set(tri) != set(POINT_NAMES):
        raise ValueError("Invalid L5 triangulation points")
    for row in tri.values():
        point = row["point_m"]
        if (not set(row["support"]) <= set(ids)
                or point is not None and (np.shape(point) != (3,) or not np.isfinite(point).all())):
            raise ValueError("Invalid L5 triangulation support or metric location")
    return doc, dict(uv_px=uv, confidence=conf, valid=valid), tri
