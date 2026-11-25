"""Package an adapted three-image prediction and measured chair as a rotatable scene."""
from pathlib import Path
import sys

import bpy

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(STUDY.with_name("multifurniture_study")))
import render_cases as renderer
from furniture import read


def export(identifier):
    registration = read(HERE / "cases" / identifier / "views" / "registration.json")
    mesh = HERE / "results" / "adapted" / identifier / "mesh.npz"
    folder = HERE / "evidence" / identifier
    # This exporter reopens the blend and compares every human and chair vertex
    # against the on-disk inputs in metres, including the source SMPL-X pose.
    renderer.export_demo(mesh, STUDY / "furniture" / registration["furniture"], folder / "scene.blend")
    scene = bpy.context.scene
    scene.render.resolution_x, scene.render.resolution_y = 850, 850
    scene.render.resolution_percentage = 100
    scene.render.filepath = str(folder / "novel_view.png")
    if "FINISHED" not in bpy.ops.render.render(write_still=True):
        raise RuntimeError("Blender did not render the novel view")
    print("Saved verified scene and novel view for", identifier)


if __name__ == "__main__":
    for name in sys.argv[sys.argv.index("--")+1:]:
        export(name)
