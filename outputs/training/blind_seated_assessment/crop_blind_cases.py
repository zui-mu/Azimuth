"""Construct and validate a same-camera partial-view test for Azimuth."""

import argparse
from hashlib import sha256
import json
from math import ceil, floor
from pathlib import Path
import shutil

import numpy as np
from PIL import Image


CROPPED_CAMERA = 'blind_front'
UPPER_BODY = (0, 12, 15, 16, 17, 18, 19, 20, 21)
ANKLES = (7, 8)
UPPER_MARGIN_PX = 2
ANKLE_MARGIN_PX = 2


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def write_json(path, item):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(item, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temporary.replace(path)


def project(camera, points):
    local = np.asarray(points, dtype=np.float64) @ np.asarray(camera['R'], dtype=np.float64).T + camera['t']
    if np.any(local[:, 2] <= 0):
        raise ValueError('Calibration check has a point behind the camera')
    homogeneous = local @ np.asarray(camera['K'], dtype=np.float64).T
    return homogeneous[:, :2] / homogeneous[:, 2:]


def find_common_crop(width, height, upper_points, ankle_points):
    """Select the largest shared 4:3 crop preserving upper points and cutting an ankle."""
    upper = np.asarray(upper_points, dtype=np.float64)
    ankles = np.asarray(ankle_points, dtype=np.float64)
    if upper.ndim != 2 or upper.shape[1] != 2 or ankles.ndim != 3 or ankles.shape[1:] != (2, 2):
        raise ValueError('Expected upper points (N, 2) and ankles (poses, 2, 2)')
    if not upper.size or not ankles.size or not np.isfinite(upper).all() or not np.isfinite(ankles).all():
        raise ValueError('Expected nonempty, finite reference projections')
    lower, upper_bound = upper.min(0), upper.max(0)
    limit = float(ankles[:, :, 1].max(axis=1).min()) - ANKLE_MARGIN_PX
    for units in range(min(width // 4, height // 3) - 1, 0, -1):
        crop_width, crop_height = 4 * units, 3 * units
        low_x = max(0, ceil(upper_bound[0] + UPPER_MARGIN_PX - crop_width))
        high_x = min(width - crop_width, floor(lower[0] - UPPER_MARGIN_PX))
        low_y = max(1, ceil(upper_bound[1] + UPPER_MARGIN_PX - crop_height))
        high_y = min(height - crop_height, floor(lower[1] - UPPER_MARGIN_PX), floor(limit - crop_height))
        if low_x <= high_x and low_y <= high_y:
            left = min(high_x, max(low_x, (width - crop_width) // 2))
            top = low_y
            return (left, top, left + crop_width, top + crop_height)
    raise ValueError('No shared calibrated crop can retain upper body and cut the lower leg for all poses')


def crop_calibration(camera, box):
    left, top, right, bottom = box
    if not (0 <= left < right <= camera['width'] and 0 <= top < bottom <= camera['height']):
        raise ValueError('Crop exceeds the source frame')
    image_transform = np.array([[1., 0., -left], [0., 1., -top], [0., 0., 1.]])
    return {**camera, 'width': right - left, 'height': bottom - top,
            'K': (image_transform @ np.asarray(camera['K'], dtype=np.float64)).tolist(),
            'crop': {'source_rectangle_px': list(box), 'source_size': [camera['width'], camera['height']],
                     'operation': 'Pillow crop, no rescale'}}


def run(stage):
    pose_ids = read_json(stage / 'pose_ids.json')
    plan = read_json(stage / 'camera_plan.json')
    render = read_json(stage / 'render_report.json')
    if (render['complete'] is not True or render['image_count'] != 36 or pose_ids != plan['pose_ids']
            or digest(stage / 'camera_plan.json') != render['camera_plan_sha256']):
        raise ValueError('Full-frame report or camera plan changed')
    full_calibration = plan['cameras']
    original = next(camera for camera in full_calibration if camera['id'] == CROPPED_CAMERA)
    joint_sets, surface_sets, full_pixels = {}, {}, {}
    for name in pose_ids:
        reference = stage / 'cases' / name / 'reference' / 'mesh.npz'
        if digest(reference) != plan['reference_mesh_sha256'][name]:
            raise ValueError(f'Reference changed since full-frame capture for {name}')
        if read_json(stage / 'cases' / name / 'full' / 'cameras.json') != full_calibration:
            raise ValueError(f'Full-frame cameras differ from shared plan for {name}')
        with np.load(reference, allow_pickle=False) as mesh:
            joint_sets[name] = np.asarray(mesh['joints_m'], dtype=np.float64)
            surface_sets[name] = np.asarray(mesh['vertices'], dtype=np.float64)
        full_pixels[name] = project(original, joint_sets[name])

    box = find_common_crop(original['width'], original['height'],
                           np.concatenate([points[list(UPPER_BODY)] for points in full_pixels.values()]),
                           np.stack([points[list(ANKLES)] for points in full_pixels.values()]))
    changed = crop_calibration(original, box)
    cropped_calibration = [changed if item['id'] == CROPPED_CAMERA else item for item in full_calibration]
    target_size = (changed['width'], changed['height'])
    checks = {}
    checksums = {}
    for name in pose_ids:
        base = stage / 'cases' / name
        full, crop = base / 'full', base / 'crop'
        (crop / 'images').mkdir(exist_ok=True, parents=True)
        for item in full_calibration:
            source = full / item['image']
            destination = crop / item['image']
            source_hash = digest(source)
            if render['image_sha256'][source.relative_to(stage).as_posix()] != source_hash:
                raise ValueError(f'Source image hash mismatch: {source}')
            if item['id'] == CROPPED_CAMERA:
                temporary = destination.with_name(destination.stem + '.tmp.png')
                with Image.open(source) as image:
                    if image.size != (original['width'], original['height']) or image.mode != 'RGB':
                        raise ValueError(f'Full capture does not match expected RGB dimensions: {source}')
                    pixels = image.crop(box)
                    pixels.save(temporary, format='PNG')
                temporary.replace(destination)
            else:
                shutil.copy2(source, destination)
                if digest(destination) != source_hash:
                    raise RuntimeError(f'Uncropped camera changed: {destination}')
            with Image.open(destination) as verified:
                verified.load()
                planned = target_size if item['id'] == CROPPED_CAMERA else (item['width'], item['height'])
                if verified.size != planned or verified.mode != 'RGB':
                    raise ValueError(f'PNG and camera dimensions differ: {destination}')
            checksums[destination.relative_to(stage).as_posix()] = digest(destination)
        write_json(crop / 'cameras.json', cropped_calibration)

        projected = project(changed, joint_sets[name])
        after = project(changed, surface_sets[name])
        before = project(original, surface_sets[name])
        reprojection_delta = max(float(np.linalg.norm(projected - (full_pixels[name] - box[:2]), axis=-1).max()),
                                 float(np.linalg.norm(after - (before - box[:2]), axis=-1).max()))
        judged = ((projected >= 0.) & (projected < target_size)).all(axis=-1)
        visible_surface = ((after >= 0.) & (after < target_size)).all(axis=-1)
        if (reprojection_delta > 1e-9 or not judged[list(UPPER_BODY)].all()
                or not (projected[list(ANKLES), 1] >= changed['height']).any()
                or visible_surface.all()):
            raise ValueError(f'Crop does not have expected projection or content for {name}')
        checks[name] = {'checked_reference_points': len(after) + len(projected),
                        'cropped_joint_count': int((~judged).sum()),
                        'cropped_ankles': [side for index, side in zip(ANKLES, ('left', 'right'), strict=True)
                                           if not judged[index]],
                        'surface_vertices_outside': int((~visible_surface).sum()),
                        'upper_body_joints_in_frame': bool(judged[list(UPPER_BODY)].all()),
                        'max_calibration_transform_error_px': reprojection_delta}

    report = {'complete': True, 'image_count': len(checksums), 'changed_camera': CROPPED_CAMERA,
              'common_rectangle_px': list(box), 'full_size': [original['width'], original['height']],
              'cropped_size': list(target_size), 'camera_plan_sha256': render['camera_plan_sha256'],
              'crop_calibration': changed, 'unchanged_camera_copies': 2 * len(pose_ids),
              'max_calibration_transform_error_px': max(row['max_calibration_transform_error_px'] for row in checks.values()),
              'checks': checks, 'image_sha256': checksums}
    write_json(stage / 'crop_report.json', report)
    print(f'Completed {len(checksums)} cropped-condition images at rectangle {box}.', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    run(args.stage.resolve())
