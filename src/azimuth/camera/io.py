"""Compatibility camera I/O wrappers over the shared camera calibration model."""

import json
from pathlib import Path

from azimuth.camera.calibration import (
    crop_camera_feature, load_camera_records, normalized_camera_feature,
    validate_calibration_record, validate_expanded_camera_view_set,
)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def validate_camera(record):
    return validate_calibration_record(record, strict=False)


def load_case_camera_bundle(folder):
    records, view_set = load_camera_records(
        folder, sort_by_id=True, require_count=3, strict=False, check_images=True,
        legacy_errors=True, return_views=True)
    validate_expanded_camera_view_set(folder, records, view_set)
    return view_set


def load_case_cameras(folder):
    return load_case_camera_bundle(folder).to_records()


def camera_vector(record):
    return normalized_camera_feature(record, strict=False)


def calibrated_crop(record, bounds):
    return crop_camera_feature(record, bounds)
