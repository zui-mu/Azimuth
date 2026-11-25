"""Frozen inference subset of extract.py."""

from itertools import combinations

import numpy as np

MIN_RAY_ANGLE_DEG = 8.0

MIN_DEPTH_M = 0.05

MIN_RESIDUAL_PX = 4.0

RESIDUAL_DIAGONAL_FRACTION = 0.0125

def local_cameras(cameras, registration):
    transform = np.asarray(registration['world_from_furniture'], dtype=float)
    if not (transform.shape == (4, 4) and np.allclose(transform[3], [0, 0, 0, 1]) and np.allclose(transform[:3, :3].T @ transform[:3, :3], np.eye(3))):
        raise ValueError('Expected registered rigid furniture in metres')
    result = []
    for record in cameras:
        rotation = np.asarray(record['R'], dtype=float)
        if np.any(np.asarray(record.get('distortion', 0)) != 0):
            raise ValueError('Expected undistorted camera pixels')
        result.append({**record, 'R': rotation @ transform[:3, :3], 't': rotation @ transform[:3, 3] + record['t']})
    return result

def rays(camera, pixels):
    rotation, offset, intrinsics = (camera['R'], camera['t'], np.asarray(camera['K']))
    direction = rotation.T @ np.linalg.solve(intrinsics, [*pixels, 1.0])
    return (-rotation.T @ offset, direction / np.linalg.norm(direction))

def projection(camera, point):
    matrix = np.asarray(camera['K']) @ camera['R']
    homogeneous = matrix @ point + np.asarray(camera['K']) @ camera['t']
    depth = homogeneous[2]
    if not np.isfinite(depth) or depth < MIN_DEPTH_M:
        return None
    pixel = homogeneous[:2] / depth
    jacobian = (matrix[:2] - pixel[:, None] * matrix[2]) / depth
    return (pixel, jacobian, float(depth))

def solve(cameras, marks, indices):
    origins, directions = (np.asarray(items) for items in zip(*(rays(cameras[i], marks[i]['pixel']) for i in indices), strict=True))
    dots = np.clip(np.abs(directions @ directions.T), 0.0, 1.0)
    angle = float(np.degrees(np.arccos(dots.min())))
    if angle < MIN_RAY_ANGLE_DEG:
        return (None, angle, 'narrow_ray_angle')
    confidence = np.sqrt([marks[i]['visibility'] * marks[i]['presence'] for i in indices])
    projectors = np.eye(3)[None] - directions[:, :, None] * directions[:, None, :]
    projectors *= confidence[:, None, None]
    rhs = np.einsum('ijk,ik->ij', projectors, origins).sum(0)
    try:
        point = np.linalg.solve(projectors.sum(0), rhs)
    except np.linalg.LinAlgError:
        return (None, angle, 'singular_rays')
    for _ in range(4):
        projected = [projection(cameras[i], point) for i in indices]
        if any((item is None for item in projected)):
            return (None, angle, 'nonpositive_depth')
        jacobian = np.vstack([weight * item[1] for weight, item in zip(confidence, projected, strict=True)])
        error = np.hstack([weight * (marks[i]['pixel'] - item[0]) for weight, item, i in zip(confidence, projected, indices, strict=True)])
        delta = np.linalg.lstsq(jacobian, error, rcond=None)[0]
        point += delta
    if not np.isfinite(point).all():
        return (None, angle, 'nonfinite')
    return (point, angle, None)

def reprojection(cameras, marks, indices, point, scales):
    output = {}
    for index in indices:
        record = projection(cameras[index], point)
        error = None if record is None else float(np.linalg.norm(record[0] - marks[index]['pixel']))
        output[index] = dict(error_px=error, depth_m=record[2] if record is not None else None, inlier=bool(error is not None and error <= scales[index]))
    return output

def fuse(cameras, observations, name):
    marks = [view['points'][name] for view in observations]
    available = [i for i, mark in enumerate(marks) if mark['valid']]
    ids = [camera['id'] for camera in cameras]
    scales = [max(MIN_RESIDUAL_PX, RESIDUAL_DIAGONAL_FRACTION * np.hypot(c['width'], c['height'])) for c in cameras]
    candidates, checks = ([], [])
    for count in range(2, len(available) + 1):
        for indices in combinations(available, count):
            point, angle, reason = solve(cameras, marks, indices)
            assessment = dict(fitted_in=[ids[i] for i in indices], best_ray_angle_deg=angle, failure=reason)
            if point is not None:
                errors = reprojection(cameras, marks, available, point, scales)
                held = {ids[i]: value for i, value in errors.items() if i not in indices}
                measurement = {ids[i]: value for i, value in errors.items() if i in indices}
                assessment.update(fitted_residuals=measurement, independently_held_out=held)
                if all((value['inlier'] for value in measurement.values())):
                    consensus = sum((value['inlier'] for value in errors.values()))
                    rmse = np.sqrt(np.mean([(errors[i]['error_px'] / scales[i]) ** 2 for i in indices]))
                    candidates.append(((-consensus, -count, rmse, -angle, indices), point, assessment))
                else:
                    assessment['failure'] = 'fitted_reprojection'
            checks.append(assessment)
    result = dict(available_views=[ids[i] for i in available], candidates=checks, reprojection_threshold_px={ids[i]: float(scale) for i, scale in enumerate(scales)})
    if not candidates:
        reason = 'fewer_than_two_visible_reads' if len(available) < 2 else 'no_geometrically_valid_support'
        return dict(**result, valid=False, xyz_m=[None] * 3, reason=reason, used_views=[], held_out_conflict=False)
    _, point, best = min(candidates, key=lambda candidate: candidate[0])
    held = best['independently_held_out']
    return dict(**result, valid=True, xyz_m=point.tolist(), reason=None, used_views=best['fitted_in'], best_ray_angle_deg=best['best_ray_angle_deg'], fitted_residuals=best['fitted_residuals'], independently_held_out=held, held_out_conflict=any((not value['inlier'] for value in held.values())))

def group(cameras, observations, order):
    points = {name: fuse(cameras, observations, name) for name in order}
    return dict(xyz_m=[points[name]['xyz_m'] for name in order], valid=[points[name]['valid'] for name in order], points=points)
