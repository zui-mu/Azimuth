"""Show the preselected high-armrest reference and two direct network outputs side by side."""
from math import pi
from pathlib import Path
import sys

import bpy
import numpy as np
from mathutils import Vector

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(HERE.with_name("multifurniture_study")))
import render_cases as renderer
from furniture import geometry, read
from export_scene import mesh_vertices_world


def main():
    case = read(HERE / "captures/probes/wrong_auxiliary/reference.json")["target"]
    row = next(r for r in read(HERE / "references/pilot.json")["examples"] if r["id"] == case)
    scene, original = renderer.new_scene(geometry(HERE / "furniture" / row["furniture"]))
    result = HERE / "results/pilot"
    sources = (
        ("Reference", HERE / "references/cases" / case / "reference/mesh.npz"),
        ("Training views", result / "meshes/fitted" / case / "mesh.npz"),
        ("Held-out views", result / "meshes/alternate" / case / "mesh.npz"),
    )
    expected = {}
    for index, (label, path) in enumerate(sources):
        offset = Vector((1.10 * (1 - index), 0., 0.))
        layer = bpy.data.collections.new(label)
        scene.collection.children.link(layer)
        for part in original.objects:
            clone = part.copy()
            layer.objects.link(clone)
            clone.location += offset
            expected[clone.name] = mesh_vertices_world(part) + np.asarray(offset)
        vertices, faces = renderer.base.load_mesh(path)
        actor = renderer.base.add_human(scene, vertices, faces)
        for collection in list(actor.users_collection):
            collection.objects.unlink(actor)
        layer.objects.link(actor)
        actor.name = label + " SMPL-X"
        actor.location = offset
        expected[actor.name] = vertices + np.asarray(offset)
        bpy.ops.object.text_add(location=(offset.x, .90, -.42), rotation=(pi / 2, 0., pi))
        mark = bpy.context.object
        mark.data.body, mark.data.align_x, mark.data.size = label, "CENTER", .083
        mat = renderer.scene_tools.new_material(label + " caption")
        renderer.base.set_material(mat, (.018, .024, .034, .6))
        mark.data.materials.append(mat)
    original.hide_render = original.hide_viewport = True
    scene.render.resolution_x, scene.render.resolution_y = 1200, 550
    scene.render.resolution_percentage = 100
    caption_bounds = np.array([[-1.65, .90, -.43], [1.65, .90, -.33]])
    centre = renderer.place_camera(scene, np.vstack([*expected.values(), caption_bounds]), (0., 5.5, 2.1))
    renderer.frame_viewport(scene, centre)
    out = result / "demo"
    out.mkdir(parents=True, exist_ok=True)
    bpy.context.preferences.filepaths.save_version = 0
    scene.render.filepath = str(out / "comparison.png")
    scene_path = out / "comparison.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(scene_path))
    bpy.ops.wm.open_mainfile(filepath=str(scene_path))
    for name, vertices in expected.items():
        np.testing.assert_allclose(mesh_vertices_world(bpy.data.objects[name]), vertices, rtol=0, atol=4e-7)
    if "FINISHED" not in bpy.ops.render.render(write_still=True):
        raise RuntimeError("Preview render failed")
    print("Verified scene and preview for", case, flush=True)


if __name__ == "__main__":
    main()
