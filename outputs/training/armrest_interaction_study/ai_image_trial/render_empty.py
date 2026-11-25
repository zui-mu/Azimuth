"""Photograph the two empty armchairs with distinct, metrically calibrated rigs."""
from math import cos, radians, sin
from pathlib import Path
import shutil
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(HERE.parent))
from render_pilot import digest, rv, save_png, scene_tools
from furniture import geometry, write


RIGS = {
    "train_low": ("armchair_low", ((21, 13, 2.61, 34), (-53, 18, 2.69, 34), (67, 17, 2.70, 34))),
    "test_high": ("armchair_high", ((30, 15, 2.67, 34), (-40, 20, 2.73, 35), (76, 13, 2.64, 34))),
}


def make_control():
    source = HERE / "empty/train_low/views"
    control = HERE / "empty/train_reach/views"
    for path in source.rglob("*"):
        if path.is_file():
            target = control / path.relative_to(source)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, target)
    write(control.parent / "source.json", dict(empty_source="train_low", purpose="Matched cameras, geometry, and background for the alternate training action."))


def photograph(name, asset_name, poses):
    folder = HERE / "empty" / name / "views"
    asset = geometry(HERE.parent / "furniture" / asset_name)
    scene, _ = scene_tools.new_scene(asset)
    rv.WIDTH, rv.HEIGHT = 512, 384
    rv.configure(scene, "BLENDER_EEVEE", 32)
    camera = scene.camera
    camera.data.type, camera.data.sensor_fit = "PERSP", "HORIZONTAL"
    camera.data.sensor_width, camera.data.clip_start = 36., .03
    target = np.array([0., .10, .255])
    records, receipts = [], []
    box_vertices, _ = scene_tools.parts_mesh(asset["collision_boxes"])
    landmarks = np.vstack((box_vertices, [[0, .05, 1.03], [0, .53, asset["floor_z"]]]))
    for camera_id, (yaw, elevation, radius, lens) in zip(("01_main", "02_aux", "03_aux"), poses, strict=True):
        az, el = map(radians, (yaw, elevation))
        offset = radius * np.array([cos(el) * sin(az), cos(el) * cos(az), sin(el)])
        specification = dict(id=camera_id, location=(target + offset).tolist(),
                             target=target.tolist(), lens_mm=lens, roll_deg=0.)
        record = rv.apply_camera(camera, specification)
        checks = rv.check_projection(scene, camera, record, landmarks)
        world_camera = landmarks @ np.asarray(record["R"]).T + record["t"]
        screen = world_camera @ np.asarray(record["K"]).T
        pixels = screen[:, :2] / screen[:, 2:]
        floor_head_margin = np.minimum(pixels, [512, 384] - pixels).min()
        if floor_head_margin <= 5:
            raise ValueError(f"Insufficient framing for the chair and seated human in {camera_id}")
        image_path = folder / record["image"]
        receipts.append(dict(sha256=save_png(scene, image_path), path=record["image"],
                             yaw_deg=yaw, elevation_deg=elevation, projection_max_px=checks["projection_max_px"],
                             minimum_framing_margin_px=float(floor_head_margin)))
        records.append(record)
    write(folder / "cameras.json", records)
    write(folder / "registration.json", dict(furniture=asset_name, world_from_furniture=np.eye(4).tolist()))
    write(folder / "capture.json", dict(views=receipts, furniture_sha256=digest(HERE.parent / "furniture" / asset_name / "furniture.json")))
    print(name, receipts, flush=True)


if __name__ == "__main__":
    if "--reuse-control" not in sys.argv:
        for group, (asset, rig) in RIGS.items():
            photograph(group, asset, rig)
    make_control()
