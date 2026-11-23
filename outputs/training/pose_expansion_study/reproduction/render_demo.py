"""Render the new held-out reference beside the public prediction, then save Blender."""
import argparse
import json
from pathlib import Path
import sys

import bpy
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:])
    sys.path.insert(0, str(args.project / "code/blender"))
    from export_scene import add_human, chair_signature, frame_viewport, load_mesh, place_camera, verify_saved_scene
    from render_views import configure

    evidence = json.loads((args.run / "demo/verification.json").read_text())
    output = args.run / "demo"
    scene = bpy.context.scene
    configure(scene, "BLENDER_EEVEE", 16)
    scene.render.resolution_x = scene.render.resolution_y = 512
    chair = chair_signature()
    reference, faces = load_mesh(args.project / evidence["reference_geometry"])
    predicted, predicted_faces = load_mesh(output / "reconstruction/mesh.npz")
    if not np.array_equal(faces, predicted_faces):
        raise ValueError("Reconstruction changed SMPL-X topology")
    actor = add_human(scene, reference, faces)
    bounds = np.concatenate([reference, predicted, *chair.values()])
    for variant, vertices in (("reference", reference), ("prediction", predicted)):
        actor.data.vertices.foreach_set("co", vertices.ravel())
        actor.data.update()
        for view, direction in (("front", (1., 4., 1.2)), ("side", (4., .1, .7))):
            place_camera(scene, bounds, direction)
            bpy.context.view_layer.update()
            scene.render.filepath = str(output / f"{variant}_{view}.png")
            if "FINISHED" not in bpy.ops.render.render(write_still=True):
                raise RuntimeError("Review render failed")
    center = place_camera(scene, bounds, (2.6, 4., 1.4))
    frame_viewport(scene, center)
    scene["pose_id"] = evidence["pose_id"]
    scene["source"] = "Direct RGB network prediction from three calibrated held-out images"
    scene.render.filepath = "//preview.png"
    destination = output / "reconstruction/scene.blend"
    bpy.context.preferences.filepaths.save_version = 0
    bpy.ops.wm.save_as_mainfile(filepath=str(destination))
    delta = verify_saved_scene(destination, chair, predicted, faces)
    (output / "blender_verification.json").write_text(json.dumps({"max_vertex_difference_m": delta,
        "chair_preserved": True, "path": str(destination)}, indent=2) + "\n", encoding="utf-8")
    print(f"RESULT {destination} max vertex difference {delta} m", flush=True)


if __name__ == "__main__":
    main()
