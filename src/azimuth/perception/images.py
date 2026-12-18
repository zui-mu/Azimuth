"""Read calibrated RGB views and build original image/observation tensors."""

import numpy as np
from PIL import Image
import torch

from azimuth.camera.calibration import (
    load_calibrated_images, validate_calibrated_images_bindings, validate_calibration_record,
)
from azimuth.camera.crop import crop_for_camera
from azimuth.camera.io import calibrated_crop, camera_vector


IMAGE_SIZE = (192, 144)


def image_tensor(image):
    resized = image.resize(IMAGE_SIZE, Image.Resampling.LANCZOS)
    return torch.from_numpy(np.array(resized).transpose(2, 0, 1).copy())


def _validated_image_list(folder, records, images):
    records = list(records) if not isinstance(records, (list, tuple)) else records
    if images is None:
        return records, load_calibrated_images(folder, records)
    return records, validate_calibrated_images_bindings(folder, records, images)


def _image_from_binding(binding):
    return Image.frombytes("RGB", (binding.width, binding.height), binding.rgb_bytes)


def _require_undistorted(records, message):
    for entry in records:
        validate_calibration_record(entry, strict=False)
        if np.any(np.asarray(entry.get("distortion", 0)) != 0):
            raise ValueError(message)


def frames(folder, records, *, images=None):
    records = list(records) if not isinstance(records, (list, tuple)) else records
    _require_undistorted(records, "Expected rectified RGB images")
    records, bindings = _validated_image_list(folder, records, images)
    photos = []
    for binding in bindings:
        photos.append(image_tensor(_image_from_binding(binding)))
    return torch.stack(photos)


def observations(folder, records, *, images=None):
    records = list(records) if not isinstance(records, (list, tuple)) else records
    _require_undistorted(records, "This experiment expects undistorted RGB inputs")
    bounds = [crop_for_camera(record) for record in records]
    records, bindings = _validated_image_list(folder, records, images)
    full, lower, cameras, crop_cameras = [], [], [], []
    for record, binding, crop_bounds in zip(records, bindings, bounds, strict=True):
        img = _image_from_binding(binding)
        full.append(image_tensor(img))
        lower.append(image_tensor(img.crop(crop_bounds)))
        cameras.append(camera_vector(record))
        crop_cameras.append(calibrated_crop(record, crop_bounds))
    return tuple(torch.stack(group) for group in (full, lower, cameras, crop_cameras))


def normalize(images):
    return images.float().div_(127.5).sub_(1.)
