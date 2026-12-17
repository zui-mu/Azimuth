"""Read calibrated RGB views and build original image/observation tensors."""

from pathlib import Path

import numpy as np
from PIL import Image
import torch

from azimuth.camera.crop import crop_for_camera
from azimuth.camera.io import calibrated_crop, camera_vector


IMAGE_SIZE = (192, 144)


def image_tensor(image):
    resized = image.resize(IMAGE_SIZE, Image.Resampling.LANCZOS)
    return torch.from_numpy(np.array(resized).transpose(2, 0, 1).copy())


def frames(folder, records):
    folder = Path(folder)
    photos = []
    for entry in records:
        if np.any(np.asarray(entry.get("distortion", 0)) != 0):
            raise ValueError("Expected rectified RGB images")
        with Image.open(folder / entry["image"]) as picture:
            if picture.size != (entry["width"], entry["height"]):
                raise ValueError(f"Calibration dimensions differ from the image in {folder}")
            photos.append(image_tensor(picture.convert("RGB")))
    return torch.stack(photos)


def observations(folder, records):
    folder = Path(folder)
    full, lower, cameras, crop_cameras = [], [], [], []
    for record in records:
        distortion = np.asarray(record.get("distortion", 0))
        if np.any(distortion != 0):
            raise ValueError("This experiment expects undistorted RGB inputs")
        with Image.open(folder / record["image"]) as file:
            img = file.convert("RGB")
        if img.size != (record["width"], record["height"]):
            raise ValueError("Image size and calibration must match")
        bounds = crop_for_camera(record)
        full.append(image_tensor(img))
        lower.append(image_tensor(img.crop(bounds)))
        cameras.append(camera_vector(record))
        crop_cameras.append(calibrated_crop(record, bounds))
    return tuple(torch.stack(group) for group in (full, lower, cameras, crop_cameras))


def normalize(images):
    return images.float().div_(127.5).sub_(1.)
