"""Save and verify comparable Blender demo scenes from full SMPL-X meshes."""

import argparse
import json
from pathlib import Path
import re
import sys

import bpy
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pose-id", required=True)
    parser.add_argument("--mesh", action="append", required=True, metavar="LABEL=PATH")
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])

    sys.path.insert(0, str(args.project / "code" / "blender"))
    from export_scene import (
        add_human, chair_signature, frame_viewport, load_mesh, place_camera, verify_saved_scene,
    )
    from render_views import configure

    meshes = {}
    for entry in args.mesh:
        label, separator, path = entry.partition("=")
        if not separator or not re.fullmatch(r"[a-z][a-z0-9_-]*", label) or label in meshes:
            parser.error("Specify distinct lower-case --mesh labels as LABEL=PATH")
        meshes[label] = load_mesh(Path(path))
    if "reference" not in meshes:
        parser.error("Specify --mesh reference=PATH to share mesh topology and framing")
    reference_faces = meshes["reference"][1]
    if not all(np.array_equal(faces, reference_faces) for _, faces in meshes.values()):
        raise ValueError("Demo meshes must have the reference SMPL-X topology")

    chair_file = str(args.project / "model" / "chair.blend")
    output = args.output.resolve()
    if output == Path(chair_file).resolve().parent:
        raise ValueError("Use an output directory separate from the source chair")
    for label in meshes:
        filenames = [output / label / "scene.blend", output / f"{label}_front.png", output / f"{label}_side.png"]
        if any(path.exists() for path in filenames):
            raise FileExistsError(f"Demo output already exists for {label}")

    bpy.ops.wm.open_mainfile(filepath=chair_file)
    bpy.context.view_layer.update()
    expected_chair = chair_signature()
    shared_bounds = np.concatenate([vertices for vertices, _ in meshes.values()] + list(expected_chair.values()))

    proofs = []
    for label, (vertices, faces) in meshes.items():
        bpy.ops.wm.open_mainfile(filepath=chair_file)
        scene = bpy.context.scene
        configure(scene, "BLENDER_EEVEE", 32)
        scene.render.resolution_x = scene.render.resolution_y = 512
        add_human(scene, vertices, faces)
        (output / label).mkdir(parents=True, exist_ok=True)
        for view, direction in (("front", (0.35, 4., .8)), ("side", (4., .1, .7))):
            place_camera(scene, shared_bounds, direction)
            bpy.context.view_layer.update()
            preview_path = output / f"{label}_{view}.png"
            scene.render.filepath = str(preview_path)
            if "FINISHED" not in bpy.ops.render.render(write_still=True) or not preview_path.is_file():
                raise RuntimeError(f"Could not render {label} {view}")

        center = place_camera(scene, shared_bounds, (2.6, 4., 1.4))
        frame_viewport(scene, center)
        scene["variant"] = label
        scene["pose_id"] = args.pose_id
        scene["source"] = "Azimuth calibrated reconstruction comparison"
        scene.render.filepath = f"//../{label}_front.png"
        bpy.context.preferences.filepaths.save_version = 0
        output_file = output / label / "scene.blend"
        bpy.ops.wm.save_as_mainfile(filepath=str(output_file))
        delta = verify_saved_scene(output_file, expected_chair, vertices, faces)
        reopened_chair = chair_signature()
        if not all(np.array_equal(reopened_chair[name], value) for name, value in expected_chair.items()):
            raise ValueError(f"Reopening {label} changed the chair mesh")
        proofs.append({"variant": label, "scene": f"{label}/scene.blend", "chair_preserved": True,
                       "max_vertex_difference_m": delta, "vertices": len(vertices), "faces": len(faces)})

    (output / "blender_verification.json").write_text(json.dumps(proofs, indent=2) + "\n", encoding="utf-8")
    print("VERIFIED", json.dumps(proofs), flush=True)


if __name__ == "__main__":
    main()
