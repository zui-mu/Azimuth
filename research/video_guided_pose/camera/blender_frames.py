"""Headless Blender rendering. Exchanges calibrated poses and meshes as files."""

import json
from pathlib import Path
import sys

import bpy
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Matrix, Vector
import numpy as np


WIDTH, HEIGHT = 1280, 720
CV = Matrix.Diagonal((1., -1., -1.))


def material(name, color, emission):
    mat = bpy.data.materials.new(name)
    mat.diffuse_color = (*color, 1.)
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    if emission:
        shader = nodes.new("ShaderNodeEmission")
        shader.inputs["Color"].default_value = (*color, 1.)
        mat.node_tree.links.new(shader.outputs[0], nodes.get("Material Output").inputs[0])
    else:
        shader = nodes.get("Principled BSDF")
        shader.inputs["Base Color"].default_value = (*color, 1.)
        shader.inputs["Roughness"].default_value = .84
    return mat


def mesh_object(name, vertices, faces):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(vertices.tolist(), [], faces.tolist())
    if mesh.validate():
        raise ValueError(f"Mesh validation changed {name}")
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    return obj


def setup(mesh_path, flat):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.unit_settings.system = "METRIC"
    scene.unit_settings.scale_length = 1.
    scene.view_settings.view_transform = "Standard"
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 1 if flat else 8
    scene.cycles.use_denoising = not flat
    scene.render.film_transparent = False
    scene.render.resolution_x, scene.render.resolution_y = WIDTH, HEIGHT
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.image_settings.compression = 10
    scene.world = bpy.data.worlds.new("Studio world")
    scene.world.use_nodes = True
    background = scene.world.node_tree.nodes.get("Background")
    background.inputs["Color"].default_value = (.61, .63, .65, 1.)
    background.inputs["Strength"].default_value = .7

    with np.load(mesh_path, allow_pickle=False) as cad:
        vertices = cad["vertices"]
        table = mesh_object("Original table CAD", vertices, cad["faces"])
    palette = ((.075, .26, .50), (.056, .20, .44), (.085, .29, .57))
    for i, rgb in enumerate(palette):
        table.data.materials.append(material(f"Table blue {i}", rgb, flat))
    for poly in table.data.polygons:
        poly.material_index = 0 if abs(poly.normal.z) > .5 else 1 + (abs(poly.normal.x) > .5)
    floor = mesh_object("Ground plane z=0", np.array([[-20, -20, 0], [20, -20, 0],
                         [20, 20, 0], [-20, 20, 0]]), np.array([[0, 1, 2, 3]]))
    floor.data.materials.append(material("Grey ground", (.63, .63, .63), flat))
    if not flat:
        for i, location in enumerate(((2, -3, 5), (-3, 1, 3.5))):
            light = bpy.data.lights.new(f"Soft light {i}", "AREA")
            light.energy, light.size = 330 if i == 0 else 180, 4.
            obj = bpy.data.objects.new(light.name, light)
            scene.collection.objects.link(obj)
            obj.location = location
            obj.rotation_euler = (Vector((0., .3, 1.)) - obj.location).to_track_quat("-Z", "Y").to_euler()
    cam_data = bpy.data.cameras.new("Fixed 32 mm lens")
    cam_data.type, cam_data.lens, cam_data.sensor_fit, cam_data.sensor_width = "PERSP", 32., "HORIZONTAL", 36.
    cam_data.clip_start, cam_data.clip_end = .04, 80.
    camera = bpy.data.objects.new("Calibrated camera", cam_data)
    scene.collection.objects.link(camera)
    scene.camera = camera
    return scene, camera, vertices


def actor(path, name, *, scale_reference=False):
    with np.load(path, allow_pickle=False) as blob:
        obj = mesh_object(name, blob["vertices"], blob["faces"])
    clay = material("Neutral clay body", (.60, .48, .40), scale_reference)
    if scale_reference:
        # Analytic studio shading preserves the scale silhouette without stochastic speckle.
        nodes, links = clay.node_tree.nodes, clay.node_tree.links
        normal = nodes.new("ShaderNodeNewGeometry")
        dot = nodes.new("ShaderNodeVectorMath")
        dot.operation = "DOT_PRODUCT"
        dot.inputs[1].default_value = Vector((-.42, -.62, .66)).normalized()
        links.new(normal.outputs["Normal"], dot.inputs[0])
        tone = nodes.new("ShaderNodeMath")
        tone.operation = "MULTIPLY_ADD"
        tone.inputs[1].default_value, tone.inputs[2].default_value = .22, .56
        links.new(dot.outputs["Value"], tone.inputs[0])
        links.new(tone.outputs[0], nodes.get("Emission").inputs["Strength"])
    obj.data.materials.append(clay)
    for polygon in obj.data.polygons:
        polygon.use_smooth = True
    return obj


def set_camera(camera, center, cv_rotation):
    transform = (cv_rotation.transposed() @ CV).to_4x4()
    transform.translation = Vector(center)
    camera.matrix_world = transform
    bpy.context.view_layer.update()


def measured_camera(scene, camera, points):
    pose = camera.matrix_world.inverted()
    r = np.array(CV @ pose.to_3x3())
    t = np.array(CV @ pose.translation)
    focal = WIDTH * camera.data.lens / camera.data.sensor_width
    k = np.array([[focal, 0., WIDTH/2], [0., focal, HEIGHT/2], [0., 0., 1.]])
    camera_points = points @ r.T + t
    if camera_points[:, 2].min() < camera.data.clip_start:
        raise ValueError("CAD points are behind the camera near plane")
    homogeneous = camera_points @ k.T
    pixels = homogeneous[:, :2] / homogeneous[:, 2:3]
    check = np.array([list(world_to_camera_view(scene, camera, Vector(point))) for point in points])
    blender = np.column_stack((check[:, 0] * WIDTH, (1 - check[:, 1]) * HEIGHT))
    error = float(np.linalg.norm(blender - pixels, axis=1).max())
    if error > .02:
        raise ValueError(f"Camera projection convention failed: {error:.5f} px")
    if (pixels < 0).any() or (pixels >= [WIDTH, HEIGHT]).any():
        raise ValueError("Furniture is clipped during orbit")
    return {"K": k.tolist(), "R": r.tolist(), "t": t.tolist(), "width": WIDTH, "height": HEIGHT,
            "distortion": [0.]*5, "projection_max_px": error, "cad_uv_px": blender.tolist()}


def render(scene, filename):
    scene.render.filepath = str(filename)
    if "FINISHED" not in bpy.ops.render.render(write_still=True) or not filename.is_file():
        raise RuntimeError(f"Missing render {filename}")


def capture(config, output):
    scene, camera, vertices = setup(config["cad_mesh"], True)
    person = actor(config["standing"], "Scale reference only", scale_reference=True)
    person.hide_render = True
    measured = []
    # Calibrate all frames first so a bad trajectory fails before running the full render.
    for row in config["frames"]:
        set_camera(camera, row["center"], Matrix(row["R"]))
        try:
            result = measured_camera(scene, camera, vertices)
        except ValueError as error:
            raise ValueError(f"{row['id']}: {error}") from error
        result.update(id=row["id"], planner_camera_id=row["planner_camera_id"])
        measured.append(result)
    for item in measured:
        r = Matrix(item["R"])
        set_camera(camera, -(r.transposed() @ Vector(item["t"])), r)
        if not person.hide_render:
            raise RuntimeError("Scale reference was enabled in an empty frame")
        render(scene, output / "empty_frames" / f"{item['id']}.png")
        if item is measured[0]:
            person.hide_render = False
            render(scene, output / "scale_reference.png")
            person.hide_render = True
    return {"frames": measured, "blender_version": bpy.app.version_string}


def render_pose(config, output):
    return render_calibrated(config, output, body=True)


def render_empty(config, output):
    return render_calibrated(config, output, body=False)


def render_calibrated(config, output, *, body):
    scene, camera, vertices = setup(config["cad_mesh"], False)
    if body:
        actor(config["body_mesh"], "Neutral SMPL-X")
    receipts = []
    for row in config["frames"]:
        r = Matrix(row["R"])
        set_camera(camera, -(r.transposed() @ Vector(row["t"])), r)
        actual = measured_camera(scene, camera, vertices)
        if any(not np.allclose(actual[key], row[key], rtol=0, atol=5e-6) for key in ("K", "R", "t")):
            raise ValueError("E3 render changed E2 calibrated camera")
        render(scene, output / f"{row['id']}.png")
        receipts.append(dict(id=row["id"], calibration_error_px=actual["projection_max_px"]))
    return {"frames": receipts, "blender_version": bpy.app.version_string}


if __name__ == "__main__":
    command, filename, output_path = sys.argv[sys.argv.index("--") + 1:]
    output = Path(output_path)
    config = json.loads(Path(filename).read_text(encoding="utf-8"))
    result = {"capture": capture, "render_pose": render_pose, "render_empty": render_empty}[command](config, output)
    (output / "blender_receipt.json").write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
