"""Render calibrated pilot cases from precomputed SMPL-X mesh and joints."""

import argparse
from hashlib import sha256
import json
from math import radians
from pathlib import Path
import sys

import bpy
from mathutils import Matrix, Vector
import numpy as np

# Blender's background Python does not add the script directory to sys.path.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from export_scene import add_human, load_mesh
from render_case import (
    HEIGHT, TARGET, VIEWS, WIDTH, add_camera, calibration,
    pixel_positions, reference_points, verify_framing, write_json,
)


JOINT_INDEX = {
    "left_hip": 1,
    "right_hip": 2,
    "left_knee": 4,
    "right_knee": 5,
    "left_ankle": 7,
    "right_ankle": 8,
    "left_shoulder": 16,
    "right_shoulder": 17,
    "left_elbow": 18,
    "right_elbow": 19,
    "left_wrist": 20,
    "right_wrist": 21,
}


def camera_positions(case_number):
    """Rotate the three input cameras slightly around the same scene target."""
    yaw = radians(4 * ((case_number - 1) % 5 - 2))
    rotate = Matrix.Rotation(yaw, 3, "Z")
    for view_id, (location, _) in VIEWS.items():
        position = Vector(location)
        if view_id != "side":
            position = TARGET + rotate @ (position - TARGET)
        yield view_id, position


def configure_render(scene, samples):
    if scene.unit_settings.system != "METRIC" or scene.unit_settings.scale_length != 1.0:
        raise ValueError("Expected seated.blend with one Blender unit per metre")
    render = scene.render
    render.resolution_x = WIDTH
    render.resolution_y = HEIGHT
    render.resolution_percentage = 100
    render.pixel_aspect_x = render.pixel_aspect_y = 1.0
    render.use_border = False
    render.use_persistent_data = True
    render.engine = "CYCLES"
    scene.cycles.samples = samples
    scene.cycles.use_denoising = True
    render.image_settings.file_format = "PNG"
    render.image_settings.color_mode = "RGB"
    render.image_settings.color_depth = "8"


def load_joints(path):
    with np.load(path, allow_pickle=False) as archive:
        joints = archive["joints_m"]
    if joints.shape != (55, 3) or not np.isfinite(joints).all():
        raise ValueError(f"{path.name}: expected 55 finite chair-space joint centers")
    return {name: joints[index].tolist() for name, index in JOINT_INDEX.items()}


def render_case(scene, source, destination, actor, chair, chair_points, cameras, source_hash):
    bpy.context.view_layer.update()
    depsgraph = bpy.context.evaluated_depsgraph_get()
    objects = [obj.evaluated_get(depsgraph) for obj in (actor, *chair.all_objects) if obj.type == "MESH"]
    for camera in cameras.values():
        verify_framing(scene, camera, objects)

    joints = load_joints(source)
    records = {key: calibration(camera, key, VIEWS[key][1]) for key, camera in cameras.items()}
    points = {**joints, **chair_points}
    pixels = {key: pixel_positions(scene, camera, points) for key, camera in cameras.items()}
    (destination / "images").mkdir(parents=True, exist_ok=True)
    (destination / "reference").mkdir(exist_ok=True)
    for key, camera in cameras.items():
        scene.camera = camera
        path = destination / records[key]["image"]
        scene.render.filepath = str(path)
        result = bpy.ops.render.render(write_still=True)
        if "FINISHED" not in result or not path.is_file():
            raise RuntimeError(f"Render failed: {path}")

    write_json(destination / "reference" / "eval_camera.json", records["side"])
    write_json(destination / "reference" / "points.json", {
        "joints_m": joints,
        "chair_points_m": chair_points,
        "pixels": pixels,
        "geometry_sha256": source_hash,
        "samples": scene.cycles.samples,
    })
    write_json(destination / "cameras.json", [records[key] for key in ("front", "left", "right")])
    print("RESULT " + json.dumps({"case": source.stem, "directory": str(destination),
                                  "views": list(cameras), "joints": len(joints)}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--geometry", required=True, type=Path, help="Pilot geometry NPZ or folder")
    parser.add_argument("--output", required=True, type=Path, help="Output parent for the cases")
    parser.add_argument("--samples", type=int, default=8, help="Cycles samples per pixel")
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
    if args.samples < 1:
        parser.error("--samples must be positive")
    source = args.geometry.resolve()
    geometry = sorted(source.glob("pilot_[0-9][0-9][0-9].npz")) if source.is_dir() else [source]
    if not geometry or not all(path.is_file() and path.stem.startswith("pilot_")
                               and path.stem[6:].isdigit() for path in geometry):
        parser.error("Expected a pilot_###.npz file or a folder containing pilot_###.npz files")
    output = args.output.resolve()

    scene = bpy.context.scene
    configure_render(scene, args.samples)
    source_actor = scene.objects["SMPL-X neutral | seated"]
    source_actor.hide_render = True
    chair = bpy.data.collections["Chair"]
    bpy.context.view_layer.update()
    _, chair_points = reference_points(scene)
    collection = bpy.data.collections.new("Pilot capture cameras")
    scene.collection.children.link(collection)
    cameras = {key: add_camera(collection, key, loc) for key, loc in camera_positions(1)}

    actor, shared_faces = None, None
    for path in geometry:
        destination = output / path.stem
        source_hash = sha256(path.read_bytes()).hexdigest()
        if (destination / "cameras.json").exists():
            metadata = destination / "reference" / "points.json"
            expected = [destination / description[1] for description in VIEWS.values()]
            expected += [destination / "reference" / "eval_camera.json", metadata]
            if all(file.is_file() for file in expected):
                provenance = json.loads(metadata.read_text(encoding="utf-8"))
                if provenance.get("geometry_sha256") != source_hash or provenance.get("samples") != args.samples:
                    raise ValueError(f"{destination}: existing case uses different inputs; choose a new output")
                print(f"SKIP {path.stem}: complete existing case", flush=True)
                continue
        vertices, faces = load_mesh(path)
        if actor is None:
            actor = add_human(scene, vertices, faces)
            shared_faces = faces
        else:
            if len(vertices) != len(actor.data.vertices) or not np.array_equal(faces, shared_faces):
                raise ValueError(f"{path.name}: pilot cases must share one SMPL-X topology")
            actor.data.vertices.foreach_set("co", vertices.ravel())
            actor.data.update()
        for key, position in camera_positions(int(path.stem[6:])):
            camera = cameras[key]
            camera.location = position
            camera.rotation_euler = (TARGET - camera.location).to_track_quat("-Z", "Y").to_euler()
        render_case(scene, path, destination, actor, chair, chair_points, cameras, source_hash)


if __name__ == "__main__":
    main()
