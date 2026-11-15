"""Render fitted variants from the original held-out camera and save Blender scenes."""
import argparse
import json
from pathlib import Path
import sys

import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from export_scene import add_human, chair_signature, frame_viewport, load_mesh, place_camera, verify_saved_scene
from render_masks import configure_camera


def make_review(source, cases, results, case_id, variant, samples):
    bpy.ops.wm.open_mainfile(filepath=str(source))
    scene = bpy.context.scene
    bpy.context.view_layer.update()
    chair = chair_signature()
    destination = results / case_id / variant
    vertices, faces = load_mesh(destination / "mesh.npz")
    add_human(scene, vertices, faces)
    scene.name = f"Azimuth | {case_id} | {variant}"
    scene["source"] = "Fitted from the three input views."
    render = scene.render
    render.resolution_percentage = 100
    render.pixel_aspect_x = render.pixel_aspect_y = 1
    render.use_border = False
    render.filepath = "//side_render.png"
    scene.cycles.samples = samples
    bounds = np.concatenate((vertices, *chair.values()))
    center = place_camera(scene, bounds, (2.6, 4., 1.4))
    frame_viewport(scene, center)
    camera = json.loads((cases / case_id / "reference" / "eval_camera.json").read_text(encoding="utf-8"))
    configure_camera(scene.camera, camera, scene)
    output = destination / "scene.blend"
    bpy.context.preferences.filepaths.save_version = 0
    bpy.ops.wm.save_as_mainfile(filepath=str(output))
    error = verify_saved_scene(output, chair, vertices, faces)
    scene = bpy.context.scene
    scene.render.filepath = str(destination / "side_render.png")
    if "FINISHED" not in bpy.ops.render.render(write_still=True):
        raise RuntimeError(f"Render failed for {case_id}/{variant}")
    print("RESULT " + json.dumps({"case": case_id, "variant": variant, "max_vertex_delta_m": error}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chair", type=Path, required=True)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--pairs", nargs="+", required=True, help="case_id/variant")
    parser.add_argument("--samples", type=int, default=12)
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:])
    source = args.chair.resolve()
    for pair in args.pairs:
        case_id, variant = pair.split("/")
        make_review(source, args.cases.resolve(), args.results.resolve(), case_id, variant, args.samples)


if __name__ == "__main__":
    main()

