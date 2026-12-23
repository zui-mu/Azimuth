"""Separate runtime inference payloads from offline scoring/reference data."""

from __future__ import annotations

from copy import deepcopy

INFERENCE_TOP_KEYS = (
    "evidence", "arrays", "route", "gate_sides", "diagnostic",
    "visual_context", "observations",
)
INFERENCE_META_KEYS = (
    "index", "split", "case", "views", "furniture", "camera_ids", "route",
)
SCORING_META_KEYS = (
    "uid", "case", "split", "index", "archive_index", "reference_joints",
    "reference_mesh", "manifest_row", "archived_arrays", "archived_input_sha",
    "archived_route", "archived_route_equal", "rgb_sha256",
)
FORBIDDEN_INFERENCE_KEYS = frozenset({
    "reference_joints", "reference_mesh", "manifest_row", "reference",
    "archived_v1_arrays", "archived_v2_arrays", "archived_arrays",
    "labels", "answer", "reference_pose",
})


def _contains_forbidden(value):
    if isinstance(value, dict):
        for key, child in value.items():
            if key in FORBIDDEN_INFERENCE_KEYS:
                return key
            found = _contains_forbidden(child)
            if found is not None:
                return found
    elif isinstance(value, (list, tuple)):
        for child in value:
            found = _contains_forbidden(child)
            if found is not None:
                return found
    return None


def split_cached_record(record):
    """Split one monolithic cached record into inference and scoring payloads.

    The inference payload never contains reference joints/meshes, manifest rows,
    archived meshes or labels. The solver only receives this payload.
    """
    meta = record.get("meta", {}) or {}
    inference = {key: deepcopy(record[key]) for key in INFERENCE_TOP_KEYS if key in record}
    inference["meta"] = {key: deepcopy(meta[key]) for key in INFERENCE_META_KEYS if key in meta}
    leaked = _contains_forbidden(inference)
    if leaked is not None:
        raise ValueError(f"Forbidden reference key leaked into inference payload: {leaked}")
    scoring = {
        "meta": {key: deepcopy(meta[key]) for key in SCORING_META_KEYS if key in meta},
    }
    for key in ("archived_v1_arrays", "archived_v2_arrays"):
        if key in record:
            scoring[key] = deepcopy(record[key])
    return inference, scoring
