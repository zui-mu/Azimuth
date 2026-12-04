"""Import a camera-planning open path and bind its decoded frames."""

import hashlib
import json
from fractions import Fraction

import numpy as np

from azimuth.geometry import Camera, look_at


WIDTH, HEIGHT, FPS = 1280, 720, 24
STOPS = (24, 54, 84, 114, 143)
FOCAL = WIDTH * 32 / 36
INTRINSICS = np.array([[FOCAL, 0., WIDTH/2], [0., FOCAL, HEIGHT/2], [0., 0., 1.]])
PLANNER_PIN = "67f7f5c054d7b43a16e6bddf07ea5b6c76492ec0"


def camera_from_record(row):
    width, height = row["width"], row["height"]
    k, r, t = (np.asarray(row[key], dtype=float) for key in ("K", "R", "t"))
    if (width, height) != (WIDTH, HEIGHT) or k.shape != (3, 3) or not np.allclose(k, INTRINSICS, atol=1e-8, rtol=0):
        raise ValueError("Unexpected fixed optics or frame dimensions")
    if (r.shape != (3, 3) or t.shape != (3,) or not np.isfinite(t).all()
            or not np.allclose(r @ r.T, np.eye(3), atol=2e-6) or not np.isclose(np.linalg.det(r), 1., atol=2e-6)):
        raise ValueError("Invalid furniture-to-camera extrinsics")
    if not np.array_equal(row.get("pixel_from_source"), np.eye(3)):
        raise ValueError("E2 requires an identity source pixel transform")
    return Camera(row["id"], k, r, t, width, height)


def sample_polyline(waypoints, fraction):
    points = np.asarray(waypoints, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3 or len(points) < 2 or not np.isfinite(points).all():
        raise ValueError("Invalid route waypoints")
    cumulative = np.r_[0., np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    if not 0 <= fraction <= 1 or cumulative[-1] <= 0:
        raise ValueError("Invalid route distance or sampling fraction")
    return np.array([np.interp(fraction*cumulative[-1], cumulative, points[:, i]) for i in range(3)])


def check_frame_times(values, time_base, expected_count):
    if len(values) != expected_count or any(Fraction(value) * time_base != Fraction(i, FPS)
                                            for i, value in enumerate(values)):
        raise ValueError("Unexpected decoded PTS sequence")
    return list(map(int, values))


def verify_cad_witness(row, vertices):
    camera = camera_from_record(row)
    expected = np.asarray(row["cad_uv_px"], dtype=float)
    world = np.asarray(vertices, dtype=float)
    local = world @ camera.R.T + camera.t
    if (local[:, 2] <= .04).any() or expected.shape != (len(world), 2) or not np.isfinite(expected).all():
        raise ValueError("Invalid positive-depth CAD projection witness")
    image = local @ camera.K.T
    error = float(np.linalg.norm(image[:, :2] / image[:, 2:3] - expected, axis=1).max())
    if error > .02:
        raise ValueError(f"CAD reprojection differs from Blender at {row['id']}: {error:.5f} px")
    return error


def planner_anchors(request, rig, path):
    if (request["up_axis"], request["length_unit"], request["floor_height_m"], request["observation"]["seed"]) != (
        "Z", "meter", 0, 17
    ):
        raise ValueError("Unexpected planner axes, scale or seed")
    digest = hashlib.sha256(json.dumps(rig, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
                            .encode("utf-8")).hexdigest()
    if (path["rig_hash"] != digest or path["status"] != "planned" or path["closed"]
            or path["length_unit"] != "meter"):
        raise ValueError("Invalid planner rig identity or open path")
    ids = path["ordered_camera_ids"]
    by_id = {row["camera_id"]: row for row in rig["cameras"]}
    if len(ids) != 5 or len(set(ids)) != 5 or set(ids) != set(by_id) or len(path["legs"]) != 4:
        raise ValueError("The E2 route must use five distinct camera stops")
    cameras = []
    for name in ids:
        row = by_id[name]
        if row["coordinate_convention"] != "world_to_camera":
            raise ValueError("Unexpected planner camera convention")
        cameras.append(camera_from_record({**row, "id": name, "t": row["T"],
                                           "pixel_from_source": np.eye(3)}))
    for i, leg in enumerate(path["legs"]):
        if [leg["from"], leg["to"]] != ids[i:i + 2]:
            raise ValueError("Planner leg ordering disagrees with stops")
        centers = [-cam.R.T @ cam.t for cam in cameras[i:i + 2]]
        for side, center in zip((0, 1), centers, strict=True):
            if not np.allclose(sample_polyline(leg["points"], side), center, rtol=0, atol=1e-6):
                raise ValueError("Path endpoint disagrees with the calibrated stop")
    return cameras


def wide_camera(first, points, target):
    center = -first.R.T @ first.t
    direction = center - target
    direction /= np.linalg.norm(direction)
    margin = np.array([WIDTH, HEIGHT]) * .045
    for distance in np.linspace(.35, 3., 54):
        position = center + distance * direction
        local = (points - position) @ first.R.T
        pixels = local @ first.K.T
        pixels = pixels[:, :2] / pixels[:, 2:3]
        if (local[:, 2].min() > .05 and (pixels >= margin).all()
                and (pixels < np.array([WIDTH, HEIGHT]) - margin).all()):
            return position
    raise ValueError("Combined scale/reference framing exceeds the wide-camera search")


def track_requests(cameras, path, wide, aim):
    centers = [-cam.R.T @ cam.t for cam in cameras]
    segments = ([[wide.tolist(), centers[0].tolist()]] + [leg["points"] for leg in path["legs"]])
    rows = []
    left = 0
    for i, (right, points) in enumerate(zip(STOPS, segments, strict=True)):
        for frame in range(left + (i != 0), right + 1):
            fraction = (frame - left) / (right - left)
            eased = fraction**2 * (3 - 2*fraction)
            frame_id = f"source_{frame:04d}"
            center = sample_polyline(points, eased)
            rotation = cameras[i].R if i == 0 or frame == right else look_at(frame_id, center, aim).R
            rows.append(dict(id=frame_id, center=center.tolist(), R=rotation.tolist(),
                             planner_camera_id=cameras[i].id if frame == right else None))
        left = right
    return rows
