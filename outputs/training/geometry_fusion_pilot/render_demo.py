"""Render and verify the three Azimuth validation scenes in background Blender."""

import json
from pathlib import Path
import sys

import bpy
import numpy as np


STAGE = Path(__file__).resolve().parent
PROJECT = Path("E:/Coding/personal/Azimuth")
DEMO = STAGE / "results" / "demo"

sys.path.insert(0, str(PROJECT / "code" / "blender"))
from export_scene import (  # noqa: E402
    add_human, chair_signature, frame_viewport, load_mesh, place_camera, verify_saved_scene,
)
from render_views import configure  # noqa: E402


def main():
    pose = json.loads((DEMO / "metrics.json").read_text(encoding="utf-8"))["pose_id"]
    mesh_paths = {
        "reference": DEMO / "reference.npz",
        "baseline": DEMO / "baseline" / "mesh.npz",
        "geometry": DEMO / "geometry" / "mesh.npz",
    }
    meshes = {name: load_mesh(path) for name, path in mesh_paths.items()}
    reference_faces = meshes["reference"][1]
    if not all(np.array_equal(faces, reference_faces) for _, faces in meshes.values()):
        raise ValueError("Validation meshes must share the reference SMPL-X topology")

    chair_path = str(PROJECT / "model" / "chair.blend")
    bpy.ops.wm.open_mainfile(filepath=chair_path)
    bpy.context.view_layer.update()
    expected_chair = chair_signature()
    shared_bounds = np.concatenate([vertices for vertices, _ in meshes.values()] + list(expected_chair.values()))

    proofs = []
    for name, (vertices, faces) in meshes.items():
        bpy.ops.wm.open_mainfile(filepath=chair_path)
        scene = bpy.context.scene
        configure(scene, "BLENDER_EEVEE", 32)
        scene.render.resolution_x = scene.render.resolution_y = 512
        add_human(scene, vertices, faces)
        for view, direction in (("front", (0.35, 4.0, 0.8)), ("side", (4.0, 0.1, 0.7))):
            place_camera(scene, shared_bounds, direction)
            bpy.context.view_layer.update()
            destination = DEMO / f"{name}_{view}.png"
            scene.render.filepath = str(destination)
            if "FINISHED" not in bpy.ops.render.render(write_still=True) or not destination.is_file():
                raise RuntimeError(f"Could not render {name} {view}")

        center = place_camera(scene, shared_bounds, (2.6, 4.0, 1.4))
        frame_viewport(scene, center)
        scene["variant"] = name
        scene["pose_id"] = pose
        scene["source"] = "Azimuth calibrated multi-view validation demo"
        scene.render.filepath = f"//../{name}_front.png"
        bpy.context.preferences.filepaths.save_version = 0
        output = DEMO / name / "scene.blend"
        output.parent.mkdir(exist_ok=True)
        bpy.ops.wm.save_as_mainfile(filepath=str(output))
        delta = verify_saved_scene(output, expected_chair, vertices, faces)
        reopened_chair = chair_signature()
        if delta != 0 or not all(np.array_equal(reopened_chair[part], value)
                                 for part, value in expected_chair.items()):
            raise ValueError(f"Reopened {name} geometry differs from its source")
        proofs.append({"variant": name, "scene": f"{name}/scene.blend",
                       "max_vertex_difference_m": delta, "chair_preserved": True,
                       "vertices": len(vertices), "faces": len(faces)})

    (DEMO / "blender_verification.json").write_text(json.dumps(proofs, indent=2) + "\n", encoding="utf-8")
    print("VERIFIED", json.dumps(proofs), flush=True)


if __name__ == "__main__":
    main()
