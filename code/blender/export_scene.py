"""Save a Blender scene containing the source chair and an evaluated SMPL-X mesh."""

import argparse
import json
from pathlib import Path
import sys

import bpy
from mathutils import Vector
import numpy as np


BODY_NAME = "SMPL-X | Fitted mesh"
CHAIR_NAME = "Chair"


def load_mesh(path):
    with np.load(path, allow_pickle=False) as archive:
        vertices = np.asarray(archive["vertices"], dtype=np.float32)
        faces = archive["faces"]
    if vertices.ndim != 2 or vertices.shape[1:] != (3,) or not len(vertices):
        raise ValueError("Expected a non-empty Nx3 vertex array")
    if not np.isfinite(vertices).all():
        raise ValueError("The fitted vertex array contains non-finite coordinates")
    if (faces.ndim != 2 or faces.shape[1:] != (3,) or not len(faces)
            or not np.issubdtype(faces.dtype, np.integer)
            or faces.min() < 0 or faces.max() >= len(vertices)):
        raise ValueError("Expected a non-empty triangle array with valid vertex indices")
    return vertices, faces


def chair_signature():
    collection = bpy.data.collections.get(CHAIR_NAME)
    chair = [item for item in collection.all_objects if item.type == "MESH"] if collection else []
    if len(chair) != 12:
        raise ValueError("The source Chair collection must contain its 12 mesh parts")
    return {obj.name: mesh_vertices_world(obj) for obj in chair}


def mesh_vertices_world(obj):
    values = np.empty((len(obj.data.vertices), 3), dtype=np.float32)
    obj.data.vertices.foreach_get("co", values.ravel())
    transform = np.asarray(obj.matrix_world, dtype=float)
    return values @ transform[:3, :3].T + transform[:3, 3]


def add_human(scene, vertices, faces):
    human = bpy.data.collections.new("Fitted human")
    scene.collection.children.link(human)
    mesh = bpy.data.meshes.new("SMPL-X evaluated surface")
    mesh.from_pydata(vertices.tolist(), [], faces.tolist())
    if mesh.validate():
        raise ValueError("Blender rejected input mesh geometry")
    mesh.update()
    for polygon in mesh.polygons:
        polygon.use_smooth = True
    material = bpy.data.materials.new("Matte neutral gray")
    material.diffuse_color = (0.43, 0.42, 0.40, 1.0)
    shader = next(node for node in material.node_tree.nodes if node.type == "BSDF_PRINCIPLED")
    shader.inputs["Base Color"].default_value = material.diffuse_color
    shader.inputs["Roughness"].default_value = 0.54
    mesh.materials.append(material)
    obj = bpy.data.objects.new(BODY_NAME, mesh)
    obj["coordinates"] = "Chair frame in metres. +X sitter right, +Y forward, +Z up."
    human.objects.link(obj)
    return obj


def place_camera(scene, bounds, direction):
    camera = scene.camera
    center = Vector((bounds.min(axis=0) + bounds.max(axis=0)) / 2)
    camera.location = center + Vector(direction)
    camera.rotation_euler = (center - camera.location).to_track_quat("-Z", "Y").to_euler()
    camera.data.type = "ORTHO"
    inverse = camera.rotation_euler.to_matrix().transposed()
    relative = np.asarray(inverse) @ (bounds - np.asarray(center)).T
    camera.data.shift_x = camera.data.shift_y = 0.0
    camera.data.ortho_scale = 1.0
    half_frame = np.max(np.abs(np.asarray(camera.data.view_frame(scene=scene))[:, :2]), axis=0)
    half_subject = np.max(np.abs(relative[:2]), axis=1)
    camera.data.ortho_scale = float(np.max(half_subject / half_frame) * 1.16)
    return center


def frame_viewport(scene, center):
    for screen in bpy.data.screens:
        for area in screen.areas:
            for space in area.spaces:
                if space.type != "VIEW_3D":
                    continue
                space.region_3d.view_location = center
                space.region_3d.view_distance = scene.camera.data.ortho_scale * 1.55
                space.region_3d.view_rotation = scene.camera.rotation_euler.to_quaternion()
                space.region_3d.view_perspective = "PERSP"
                space.shading.color_type = "MATERIAL"


def verify_saved_scene(output, expected_chair, expected_vertices, expected_faces):
    bpy.ops.wm.open_mainfile(filepath=str(output))
    bpy.context.view_layer.update()
    scene = bpy.context.scene
    if scene.unit_settings.system != "METRIC" or scene.unit_settings.scale_length != 1.0:
        raise ValueError("Export changed the metre-scale units")
    chair = chair_signature()
    if chair.keys() != expected_chair.keys() or not all(
        np.allclose(chair[name], original, rtol=0, atol=1e-7)
        for name, original in expected_chair.items()
    ):
        raise ValueError("Export altered the chair part geometry")
    obj = scene.objects[BODY_NAME]
    vertices = mesh_vertices_world(obj)
    if vertices.shape != expected_vertices.shape:
        raise ValueError("Export changed the fitted vertex count")
    position_error = float(np.max(np.linalg.norm(vertices - expected_vertices, axis=1)))
    if position_error > 1e-7:
        raise ValueError(f"Export altered the fitted mesh coordinates by {position_error:.6g} m")
    faces = np.asarray([tuple(face.vertices) for face in obj.data.polygons])
    if not np.array_equal(faces, expected_faces):
        raise ValueError("Export changed the fitted triangle topology")
    return position_error


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mesh", required=True, type=Path, help="NPZ with chair-space vertices and faces")
    parser.add_argument("--output", required=True, type=Path, help="Destination Blender file")
    parser.add_argument("--preview", type=Path, help="Optional side-view PNG")
    arguments = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    args = parser.parse_args(arguments)
    output = args.output.resolve()
    preview = args.preview.resolve() if args.preview else None
    if output.suffix.lower() != ".blend" or output == Path(bpy.data.filepath).resolve():
        parser.error("--output must be a new Blender file path distinct from the chair source")
    if preview and preview.suffix.lower() != ".png":
        parser.error("--preview must be a PNG path")

    scene = bpy.context.scene
    if scene.unit_settings.system != "METRIC" or scene.unit_settings.scale_length != 1.0 or not scene.camera:
        raise ValueError("Open the metre-scale source chair with its preview camera before export")
    bpy.context.view_layer.update()
    chair = chair_signature()
    vertices, faces = load_mesh(args.mesh)
    add_human(scene, vertices, faces)

    scene.name = "Azimuth | Fitted seat reconstruction"
    scene["source"] = "Reconstruction loaded from fitted SMPL-X surface vertices."
    render = scene.render
    render.resolution_x, render.resolution_y = 780, 900
    render.resolution_percentage = 100
    render.image_settings.file_format = "PNG"
    render.filepath = "//preview.png"
    bounds = np.concatenate((vertices, *chair.values()))
    center = place_camera(scene, bounds, (2.6, 4.0, 1.4))
    frame_viewport(scene, center)
    output.parent.mkdir(parents=True, exist_ok=True)
    bpy.context.preferences.filepaths.save_version = 0
    bpy.ops.wm.save_as_mainfile(filepath=str(output))
    position_error = verify_saved_scene(output, chair, vertices, faces)

    if preview:
        scene = bpy.context.scene
        place_camera(scene, bounds, (4.0, 0.14, 0.18))
        preview.parent.mkdir(parents=True, exist_ok=True)
        scene.render.filepath = str(preview)
        if "FINISHED" not in bpy.ops.render.render(write_still=True) or not preview.is_file():
            raise RuntimeError("Blender did not produce the requested preview")

    print("RESULT " + json.dumps({
        "output": str(output),
        "vertices": len(vertices),
        "faces": len(faces),
        "chair_parts": len(chair),
        "maximum_vertex_delta_m": position_error,
        "preview": str(preview) if preview else None,
    }), flush=True)


if __name__ == "__main__":
    main()
