"""Public ray and backprojection operations over CameraModel."""

from __future__ import annotations

from azimuth.camera.model import CameraModel


def _require_model(camera):
    if not isinstance(camera, CameraModel):
        raise ValueError("camera must be a CameraModel")
    return camera


def camera_center(camera):
    return _require_model(camera).camera_center()


def ray_from_pixel(camera, pixel):
    return _require_model(camera).ray_from_pixel(pixel)


def backproject_pixel(camera, pixel, depth, *, depth_kind="z"):
    return _require_model(camera).backproject_pixel(pixel, depth, depth_kind=depth_kind)


def project_pixels(camera, points, *, near_clip=0.0):
    return _require_model(camera).project_pixels(points, near_clip=near_clip)


def project_normalized(camera, points, *, near_clip=0.0):
    return _require_model(camera).project_normalized(points, near_clip=near_clip)


__all__ = ["camera_center", "ray_from_pixel", "backproject_pixel", "project_pixels", "project_normalized"]
