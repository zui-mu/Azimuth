"""Frozen inference subset of case.py."""

from pathlib import PurePosixPath

import numpy as np

from PIL import Image

from .geometry import Camera

def finite_array(value, shape, name):
    try:
        array = np.asarray(value, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(f'Invalid {name}') from exc
    if array.shape != shape or not np.isfinite(array).all():
        raise ValueError(f'Invalid {name}: expected finite values with shape {shape}')
    return array

def decode_camera(case_dir, item, image_directory):
    if not isinstance(item, dict):
        raise ValueError('Each camera must be an object')
    required_fields = ('id', 'image', 'width', 'height', 'K', 'R', 't', 'distortion')
    if not all((key in item for key in required_fields)):
        raise ValueError('Camera calibration fields are missing')
    name, image = (item['id'], item['image'])
    if not isinstance(name, str) or not name or (not isinstance(image, str)) or ('\\' in image):
        raise ValueError('Invalid camera ID or image path')
    relative = PurePosixPath(image)
    if relative.parts != (image_directory, f'{name}.png'):
        raise ValueError(f'Expected {image_directory}/<camera-id>.png for {name}')
    path = case_dir / relative
    if path.resolve().parent != (case_dir / image_directory).absolute():
        raise ValueError(f'Image path must stay inside {image_directory}: {image}')
    width, height = (item['width'], item['height'])
    if type(width) is not int or type(height) is not int or min(width, height) < 1:
        raise ValueError(f'Invalid calibrated image dimensions for {name}')
    K = finite_array(item['K'], (3, 3), f'{name}.K')
    R = finite_array(item['R'], (3, 3), f'{name}.R')
    t = finite_array(item['t'], (3,), f'{name}.t')
    distortion = finite_array(item['distortion'], (5,), f'{name}.distortion')
    if min(K[0, 0], K[1, 1]) <= 0 or not np.allclose(K[2], (0.0, 0.0, 1.0)) or abs(K[1, 0]) > 1e-08:
        raise ValueError(f'Invalid pinhole intrinsics for {name}')
    if not np.allclose(R @ R.T, np.eye(3), atol=1e-05) or not np.isclose(np.linalg.det(R), 1.0):
        raise ValueError(f'Invalid proper rotation for {name}')
    if np.any(distortion):
        raise ValueError(f'Synthetic pinhole case requires zero lens distortion for {name}')
    with Image.open(path) as rgb:
        rgb.load()
        if rgb.format != 'PNG' or rgb.size != (width, height):
            raise ValueError(f'PNG dimensions do not match calibration for {name}')
    return Camera(name, K, R, t, width, height)
