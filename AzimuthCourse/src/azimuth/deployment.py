"""Map issued checkpoint identities to local copies, without discovery."""
import json
import os
from pathlib import Path

from .core.assets import course_root, asset_mode, asset_root, digest

PINS = {
    "deployment.json": "4e40a51c65ef476d74142bd3d3785eaf3432c5e6d1a0223836b23043a5e4ed56",
    "course_candidates.json": "f5359f67ff8d6efff07b826e4de4659d007b70d899f8a42e284fe5577946947b",
}


def index():
    config = course_root() / "configs"
    for key, expected in PINS.items():
        if digest(config / key) != expected:
            raise ValueError(f"Invalid course release identity: {key}")
    return json.loads((config / "deployment.json").read_bytes())


def deployed(source):
    entries = index()
    item = next((v for v in entries.values() if v["origin"] == str(source)), None)
    if not item:
        raise ValueError(f"Not released for standalone execution: {source}")
    root = asset_root().resolve()
    path = (root / item["location"]).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError(f"Missing or escaped candidate: {item['location']}")
    if path.stat().st_size != item["bytes"] or digest(path) != item["sha256"]:
        raise ValueError(f"Candidate identity mismatch: {item['location']}")
    return path


def pin_profile():
    items = index()
    for var, role in [("AZIMUTH_MODEL_BUNDLE_SHA256", "bundle"),
                      ("AZIMUTH_DECODER_RECEIPT_SHA256", "review")]:
        expected = items[role]["sha256"]
        if os.environ.setdefault(var, expected) != expected:
            raise ValueError(f"Conflicting trust anchor: {var}")
    if asset_mode() == "standalone":
        deployed(items["review"]["origin"])


def verify_profile(name, config=None):
    from .candidates import resolve_candidate
    from .pipeline import create_session
    from .runtime_config import apply_runtime_config
    from .prediction.unified.runtime import UnifiedV1
    from .prediction.unified.manifest import verify_manifest
    from .presentation.blender_export import find_blender
    from .prediction.unified._core.dwpose import _read_cpu_net

    runtime = apply_runtime_config(config)
    manifest = verify_manifest()
    args, second = resolve_candidate(name)
    session = create_session(**args)
    if second:
        UnifiedV1(decoder_checkpoint=args["decoder_checkpoint"], regression_checkpoint=second,
                  gate_checkpoint=args["gate_checkpoint"]).eval()
    detectors = {}
    for key in ("unified.yolox_l", "unified.dwpose"):
        path = session["asset_paths"][key]
        if _read_cpu_net(path).empty():
            raise ValueError(f"Empty detector {key}")
        detectors[key] = str(path)
    try:
        from .core.assets import asset_path
        blender = dict(executable=str(find_blender()), rig=str(asset_path("blender.authoring_rig")))
    except (ValueError, RuntimeError, FileNotFoundError):
        blender = None
    return dict(profile=name, solver="obstacle_v5", mode=asset_mode(), runtime=runtime,
                files=len(manifest["files"]), checkpoints={k: digest(p) for k, p in args.items()},
                second=digest(second) if second else None, detectors=detectors, blender=blender)
