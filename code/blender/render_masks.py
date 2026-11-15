"""Render calibrated visible-human masks from synthetic Azimuth scenes."""

import argparse
import json
from pathlib import Path
import struct
import sys
from tempfile import NamedTemporaryFile
import zlib

import bpy
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Matrix, Vector
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from export_scene import add_human, load_mesh


SUBJECT = "SMPL-X neutral | seated"
CAMERA_IDS = ("front", "left", "right", "side")
SENSOR_MM = 36.0


def emission_material(name, value):
    material = bpy.data.materials.new(name)
    nodes = material.node_tree.nodes
    nodes.clear()
    shader = nodes.new("ShaderNodeEmission")
    shader.inputs["Color"].default_value = (value, value, value, 1.0)
    output = nodes.new("ShaderNodeOutputMaterial")
    material.node_tree.links.new(shader.outputs["Emission"], output.inputs["Surface"])
    return material


def assign_material(obj, material):
    # Object-level override keeps the geometry and material slots of the source untouched.
    if not obj.material_slots:
        obj.data.materials.append(material)
    for slot in obj.material_slots:
        slot.link = "OBJECT"
        slot.material = material


def camera_records(project_dir, case_id):
    case_dir = project_dir / "data" / "cases" / case_id
    input_records = json.loads((case_dir / "cameras.json").read_text(encoding="utf-8"))
    side_record = json.loads((case_dir / "reference" / "eval_camera.json").read_text(encoding="utf-8"))
    records = {record["id"]: record for record in [*input_records, side_record]}
    if len(input_records) != 3 or set(records) != set(CAMERA_IDS) or side_record["id"] != "side":
        raise ValueError(f"{case_id}: expected three input cameras and a distinct side camera")
    return records


def configure_camera(camera, record, scene):
    width, height = record["width"], record["height"]
    K, R, t = map(np.asarray, (record["K"], record["R"], record["t"]))
    if (any(record["distortion"]) or width < height or K[0, 0] <= 0
            or not np.isclose(K[0, 0], K[1, 1]) or not np.isclose(K[0, 1], 0)
            or not np.isclose(K[1, 0], 0) or not np.allclose(K[2], [0, 0, 1])):
        raise ValueError(f"{record['id']}: expected a zero-distortion square-pixel camera")
    render = scene.render
    render.resolution_x = width
    render.resolution_y = height
    camera.data.type = "PERSP"
    camera.data.sensor_fit = "HORIZONTAL"
    camera.data.sensor_width = SENSOR_MM
    camera.data.lens = K[0, 0] * SENSOR_MM / width
    camera.data.shift_x = (width / 2 - K[0, 2]) / width
    camera.data.shift_y = (K[1, 2] - height / 2) / width
    camera.data.clip_start = 0.05
    camera.data.clip_end = 100
    cv_from_world = np.eye(4)
    cv_from_world[:3, :3] = R
    cv_from_world[:3, 3] = t
    blender_from_cv = np.diag([1, -1, -1, 1])
    camera.matrix_world = Matrix(np.linalg.inv(blender_from_cv @ cv_from_world).tolist())
    bpy.context.view_layer.update()
    for point in ((0, 0, 0), (.15, .20, -.35), (-.16, -.12, .8)):
        xyz = R @ point + t
        pixel = K @ xyz
        screen = world_to_camera_view(scene, camera, Vector(point))
        error = np.linalg.norm(pixel[:2] / pixel[2] - [screen.x * width, (1.0 - screen.y) * height])
        if error > .05:
            raise ValueError(f"{record['id']}: calibration mismatch {error:.3f} px")


def configure_render(scene, samples):
    render = scene.render
    render.engine = "CYCLES"
    scene.cycles.samples = samples
    scene.cycles.use_adaptive_sampling = False
    scene.cycles.use_denoising = False
    render.resolution_percentage = 100
    render.pixel_aspect_x = render.pixel_aspect_y = 1.0
    render.use_border = False
    render.film_transparent = False
    render.image_settings.file_format = "PNG"
    render.image_settings.color_mode = "RGB"
    render.image_settings.color_depth = "8"
    scene.compositing_node_group = None
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "None"
    scene.view_settings.exposure = 0.0
    scene.view_settings.gamma = 1.0
    world = bpy.data.worlds.new("Mask background")
    world.color = (0, 0, 0)
    background = next(n for n in world.node_tree.nodes if n.type == "BACKGROUND")
    background.inputs["Strength"].default_value = 0.0
    scene.world = world


def png_chunk(name, payload):
    checksum = zlib.crc32(name + payload)
    return struct.pack(">I", len(payload)) + name + payload + struct.pack(">I", checksum)


def write_mask(path, mask):
    height, width = mask.shape
    header = struct.pack(">IIBBBBB", width, height, 8, 0, 0, 0, 0)
    # PNG uses top-down scanlines with one filter byte before each row.
    rows = np.zeros((height, width + 1), dtype=np.uint8)
    rows[:, 1:] = mask
    data = (b"\x89PNG\r\n\x1a\n" + png_chunk(b"IHDR", header)
            + png_chunk(b"IDAT", zlib.compress(rows.tobytes())) + png_chunk(b"IEND", b""))
    path.write_bytes(data)


def render_mask(scene, camera, record, destination):
    configure_camera(camera, record, scene)
    scene.camera = camera
    with NamedTemporaryFile(suffix=".png", dir=destination.parent, delete=False) as tmp:
        temporary = Path(tmp.name)
    try:
        scene.render.filepath = str(temporary)
        if "FINISHED" not in bpy.ops.render.render(write_still=True):
            raise RuntimeError(f"{record['id']}: mask pass failed")
        image = bpy.data.images.load(str(temporary), check_existing=False)
        try:
            width, height = image.size
            pixels = np.empty(width * height * 4, dtype=np.float32)
            image.pixels.foreach_get(pixels)
            # Blender pixel buffers start at the lower left. Threshold in scene-linear RGB.
            mask = (pixels.reshape(height, width, 4)[::-1, :, 0] >= .5).astype(np.uint8) * 255
        finally:
            bpy.data.images.remove(image)
        if (width, height) != (record["width"], record["height"]) or not 0 < np.count_nonzero(mask) < mask.size:
            raise ValueError(f"{record['id']}: invalid or empty segmentation mask")
        write_mask(destination, mask)
        return int(np.count_nonzero(mask))
    finally:
        temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="Root for <case>/masks/")
    parser.add_argument("--cases", nargs="+", default=["synth_001", "pilot_002", "pilot_006"])
    parser.add_argument("--samples", type=int, default=8)
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
    if args.samples < 1 or any(name not in ("synth_001", "head_turn_001") and
                                (not name.startswith("pilot_") or not name[6:].isdecimal())
                                for name in args.cases):
        parser.error("Expected a positive sample count and valid synthetic case IDs")

    scene = bpy.context.scene
    configure_render(scene, args.samples)
    subject = scene.objects[SUBJECT]
    visible, occluder = emission_material("White silhouette", 1), emission_material("Black occlusion", 0)
    for obj in scene.objects:
        if obj.type == "MESH":
            assign_material(obj, visible if obj == subject else occluder)
    settings = bpy.data.cameras.new("Mask camera")
    camera = bpy.data.objects.new(settings.name, settings)
    scene.collection.objects.link(camera)
    added_subject = None
    counts = {}
    for case_id in args.cases:
        records = camera_records(args.project, case_id)
        subject.hide_render = case_id != "synth_001"
        if added_subject is not None:
            bpy.data.objects.remove(added_subject, do_unlink=True)
            added_subject = None
        if subject.hide_render:
            geometry = args.project / "data" / "cases" / case_id / "reference" / "mesh.npz"
            if not geometry.is_file():
                geometry = args.project / "data" / "training" / "pilot_geometry" / f"{case_id}.npz"
            added_subject = add_human(scene, *load_mesh(geometry))
            assign_material(added_subject, visible)
        destination = (args.output / case_id / "masks").resolve()
        destination.mkdir(parents=True, exist_ok=True)
        counts[case_id] = {view: render_mask(scene, camera, records[view], destination / f"{view}.png")
                           for view in CAMERA_IDS}
        print(json.dumps({case_id: counts[case_id]}), flush=True)
    print("RESULT " + json.dumps({"foreground_pixels": counts}), flush=True)


if __name__ == "__main__":
    main()
