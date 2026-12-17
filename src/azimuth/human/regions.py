"""Neutral SMPL-X template region indices in native coordinates."""

import hashlib
import json
import numpy as np


SIDES = {"left": 1, "right": -1}  # Native SMPL-X +X is the person's left.
REGION_DEFINITION = "native_geometry_thresholds_v1"
REGION_PARTS = ("seat", "heel", "forefoot")
REGION_POLICY = {
    "seat": "y in (-0.73, -0.38) and z < -0.067 and x*side > 0.02",
    "heel": "y < -1.225 and x*side > 0.03 and z < -0.024",
    "forefoot": "y < -1.225 and x*side > 0.03 and z >= -0.024",
}


def _template_array(template):
    if hasattr(template, "detach"):
        template = template.detach().cpu().numpy()
    data = np.asarray(template)
    if data.ndim != 2 or data.shape[1] != 3:
        raise ValueError("Expected the native SMPL-X rest template with shape (V, 3)")
    return data


def body_regions(template):
    x, y, z = _template_array(template).T
    posterior_pelvis_and_thigh = (y > -0.73) & (y < -0.38) & (z < -0.067)
    foot = y < -1.225
    return {
        side: {
            "seat": np.flatnonzero(posterior_pelvis_and_thigh & (x * sign > 0.02)),
            "heel": np.flatnonzero(foot & (x * sign > 0.03) & (z < -0.024)),
            "forefoot": np.flatnonzero(foot & (x * sign > 0.03) & (z >= -0.024)),
        }
        for side, sign in SIDES.items()
    }


def region_registry(template):
    template = _template_array(template)
    regions = body_regions(template)
    entries = {}
    for side in ("left", "right"):
        for part in REGION_PARTS:
            ids = regions[side][part]
            if not isinstance(ids, np.ndarray) or ids.ndim != 1 or not len(ids):
                raise ValueError(f"Empty or invalid region {side}_{part}")
            entries[f"{side}_{part}"] = {
                "side": side, "part": part, "count": int(len(ids)),
                "indices": ids.tolist(),
                "indices_sha256": hashlib.sha256(ids.astype("<i8").tobytes()).hexdigest(),
            }
    payload = {name: entry["indices_sha256"] for name, entry in sorted(entries.items())}
    return {
        "schema_version": 1, "definition": REGION_DEFINITION, "policy": REGION_POLICY,
        "sides": SIDES, "entries": entries,
        "registry_sha256": hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest(),
        "vertex_count": int(len(template)),
    }


__all__ = ["SIDES", "REGION_DEFINITION", "REGION_PARTS", "REGION_POLICY", "body_regions", "region_registry"]
