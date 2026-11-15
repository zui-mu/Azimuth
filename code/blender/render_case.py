"""Render a calibrated static SMPL-X and chair case in background Blender."""

import argparse
from itertools import product
import json
from pathlib import Path
import sys

import bpy
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Matrix, Vector


WIDTH, HEIGHT = 1280, 720
SENSOR_WIDTH_MM = 36.0
LENS_MM = 32.0
TARGET = Vector((0.0, 0.14, 0.26))
VIEWS = {
    "front": ((0.0, 3.28, 0.66), "images/front.png"),
    "left": ((-2.22, 2.42, 0.79), "images/left.png"),
    "right": ((2.22, 2.42, 0.72), "images/right.png"),
    "side": ((3.24, 0.46, 0.47), "reference/side.png"),
}


def add_camera(collection, view_id, position):
    name = f"Capture | {view_id}"
    settings = bpy.data.cameras.new(name)
    settings.type = "PERSP"
    settings.sensor_fit = "HORIZONTAL"
    settings.sensor_width = SENSOR_WIDTH_MM
    settings.lens = LENS_MM
    settings.clip_start = 0.05
    camera = bpy.data.objects.new(name, settings)
    collection.objects.link(camera)
    camera.location = position
    camera.rotation_euler = (TARGET - camera.location).to_track_quat("-Z", "Y").to_euler()
    return camera


def calibration(camera, view_id, image):
    # Square pixels, horizontal sensor fit, centered lens and no distortion.
    focal_px = camera.data.lens * WIDTH / camera.data.sensor_width
    # Convert Blender camera-local right/up/back to OpenCV right/down/forward.
    world_to_cv = Matrix.Diagonal((1, -1, -1, 1)) @ camera.matrix_world.inverted()
    return {
        "id": view_id, "image": image, "width": WIDTH, "height": HEIGHT,
        "K": [[focal_px, 0.0, WIDTH / 2], [0.0, focal_px, HEIGHT / 2], [0.0, 0.0, 1.0]],
        "R": [list(row) for row in world_to_cv.to_3x3()],
        "t": list(world_to_cv.to_translation()),
        "distortion": [0.0] * 5,
    }


def reference_points(scene):
    rig = scene.objects["SMPL-X skeleton"]
    joints = {
        f"{side}_{name}": list(rig.matrix_world @ rig.pose.bones[f"{name}.{suffix}"].head)
        for side, suffix in (("left", "L"), ("right", "R"))
        for name in ("shoulder", "elbow", "wrist", "hip", "knee", "ankle")
    }
    seat = scene.objects["seat"]
    corners = [seat.matrix_world @ Vector(corner) for corner in seat.bound_box]
    x0, y0, z0 = (min(point[i] for point in corners) for i in range(3))
    x1, y1, z1 = (max(point[i] for point in corners) for i in range(3))
    chair_points = {
        f"seat_{side}_{end}_{height}": [x, y, z]
        for (side, x), (end, y), (height, z) in product(
            (("left", x0), ("right", x1)),
            (("back", y0), ("front", y1)),
            (("bottom", z0), ("top", z1)),
        )
    }
    return joints, chair_points


def verify_framing(scene, camera, objects):
    for obj in objects:
        for corner in obj.bound_box:
            p = world_to_camera_view(scene, camera, obj.matrix_world @ Vector(corner))
            if p.z <= camera.data.clip_start or not (0.025 < p.x < 0.975 and 0.025 < p.y < 0.975):
                raise ValueError(f"{camera.name}: {obj.name} exceeds the camera framing margin")


def pixel_positions(scene, camera, points):
    pixels = {}
    for name, xyz in points.items():
        p = world_to_camera_view(scene, camera, Vector(xyz))
        if p.z <= camera.data.clip_start:
            raise ValueError(f"{camera.name}: {name} behind the near plane")
        pixels[name] = [WIDTH * p.x, HEIGHT * (1.0 - p.y)]
    return pixels


def write_json(path, doc):
    path.write_text(json.dumps(doc, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path, help="Output case directory")
    parser.add_argument("--samples", type=int, default=24, help="Cycles samples per pixel")
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
    if args.samples < 1:
        parser.error("--samples must be positive")
    output = args.output.resolve()

    scene = bpy.context.scene
    if scene.unit_settings.system != "METRIC" or scene.unit_settings.scale_length != 1.0:
        raise ValueError("Expected seated.blend with one Blender unit per metre")
    render = scene.render
    render.resolution_x = WIDTH
    render.resolution_y = HEIGHT
    render.resolution_percentage = 100
    render.pixel_aspect_x = render.pixel_aspect_y = 1.0
    render.use_border = False
    render.engine = "CYCLES"
    scene.cycles.samples = args.samples
    scene.cycles.use_denoising = True
    render.image_settings.file_format = "PNG"
    render.image_settings.color_mode = "RGB"
    render.image_settings.color_depth = "8"

    collection = bpy.data.collections.new("Experiment capture cameras")
    scene.collection.children.link(collection)
    cameras = {key: add_camera(collection, key, position) for key, (position, _) in VIEWS.items()}
    bpy.context.view_layer.update()

    joints, chair_points = reference_points(scene)
    depsgraph = bpy.context.evaluated_depsgraph_get()
    actor = scene.objects["SMPL-X neutral | seated"]
    chair = bpy.data.collections["Chair"]
    objects = [obj.evaluated_get(depsgraph) for obj in (actor, *chair.all_objects) if obj.type == "MESH"]
    for camera in cameras.values():
        verify_framing(scene, camera, objects)

    records = {
        key: calibration(cameras[key], key, image) for key, (_, image) in VIEWS.items()
    }
    points = {**joints, **chair_points}
    pixels = {key: pixel_positions(scene, camera, points) for key, camera in cameras.items()}

    (output / "images").mkdir(parents=True, exist_ok=True)
    (output / "reference").mkdir(exist_ok=True)
    for key, camera in cameras.items():
        scene.camera = camera
        render.filepath = str(output / records[key]["image"])
        result = bpy.ops.render.render(write_still=True)
        if "FINISHED" not in result or not Path(render.filepath).is_file():
            raise RuntimeError(f"Render failed: {key}")

    write_json(output / "cameras.json", [records[key] for key in ("front", "left", "right")])
    write_json(output / "reference" / "eval_camera.json", records["side"])
    write_json(output / "reference" / "points.json", {
        "joints_m": joints,
        "chair_points_m": chair_points,
        "pixels": pixels,
    })
    print("RESULT " + json.dumps({"output": str(output), "views": list(cameras),
                                  "joints": len(joints), "chair_points": len(chair_points)}))


if __name__ == "__main__":
    main()

