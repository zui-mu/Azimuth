"""Photograph all three heights from exactly the same calibration within each split."""
from hashlib import sha256
from pathlib import Path
import sys

import bpy
import numpy as np

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(HERE.with_name("multifurniture_study")))
import render_cases as renderer
from furniture import geometry, read, write

RIGS = {
    "train": ((-71,17,2.87,30.0,.32),(-45,12,2.82,30.4,-.15),(-22,20,2.96,31.,.12),
              (19,13,2.92,30.35,-.3),(45,16,2.86,30.5,.29),(72,21,2.98,30.8,-.22)),
    "val": ((-60,20,2.92,30.55,.27),(-2,16,2.91,30.33,-.18),(53,12,2.95,31.08,.14)),
    "blind": ((-56,11,2.92,30.75,-.21),(7,21,2.86,30.62,.34),(63,17,2.96,31.25,-.4)),
}
PALETTES = {
    "train": (((.44,.31,.26),(.33,.23,.43),(.20,.35,.32),(.57,.49,.38),(.47,.61,.62)),
              ((.49,.38,.28),(.45,.29,.21),(.31,.34,.40),(.64,.51,.59),(.69,.56,.38))),
    "val": (((.52,.36,.22),(.16,.34,.32),(.40,.29,.26),(.62,.45,.47),(.57,.64,.51)),
            ((.43,.34,.30),(.28,.24,.42),(.28,.31,.22),(.49,.57,.41),(.63,.56,.61))),
    "blind": (((.50,.31,.34),(.27,.38,.37),(.33,.31,.41),(.56,.57,.38),(.50,.64,.63)),
              ((.41,.36,.24),(.46,.33,.24),(.21,.32,.36),(.62,.46,.49),(.57,.61,.52))),
}


def render(split):
    source = HERE / "references" / f"{split}.json"
    rows = read(source)["examples"]
    images, rigs, maximum = {}, {}, 0.
    renderer.RIGS[split] = RIGS[split]
    specs = list(renderer.specs(split))
    for name in sorted({row["furniture"] for row in rows}):
        asset = geometry(HERE / "furniture" / name)
        scene, _ = renderer.new_scene(asset)
        rv = renderer.render_views
        rv.WIDTH, rv.HEIGHT = 512,384
        rv.configure(scene,"BLENDER_EEVEE",8)
        camera = scene.camera
        camera.data.type, camera.data.sensor_fit = "PERSP","HORIZONTAL"
        camera.data.sensor_width, camera.data.clip_start = 36.,.03
        records = [rv.apply_camera(camera, spec) for spec in specs]
        rigs[name] = records
        cases = [row for row in rows if row["furniture"]==name]
        first = HERE / "references/cases" / cases[0]["id"] / "reference/mesh.npz"
        vertices, faces = renderer.base.load_mesh(first)
        actor = renderer.base.add_human(scene, vertices, faces)
        setup = renderer.scene_tools.full_style(scene, actor, faces)
        for row in cases:
            mesh = HERE / "references/cases" / row["id"] / "reference/mesh.npz"
            assert sha256(mesh.read_bytes()).hexdigest() == row["reference_sha256"]["mesh.npz"]
            with np.load(mesh, allow_pickle=False) as data:
                vertices, joints = data["vertices"], data["joints_m"]
                assert np.array_equal(faces, data["faces"])
            actor.data.vertices.foreach_set("co", vertices.ravel())
            actor.data.update()
            group = int(row["pair"].split("_")[1]) - 1
            for look in ("plain","varied"):
                renderer.scene_tools.apply_style(actor, setup, look, PALETTES[split][group%2], group)
                path = HERE / "captures" / look / "cases" / row["id"] / "views"
                write(path/"cameras.json",records)
                write(path/"registration.json",dict(furniture=name,world_from_furniture=np.eye(4).tolist()))
                for record,spec in zip(records,specs,strict=True):
                    assert rv.apply_camera(camera,spec)==record
                    check=rv.check_projection(scene,camera,record,np.vstack((joints,vertices[::50])))
                    assert check["joint_in_frame_count"]==55, row["id"]
                    maximum=max(maximum,check["projection_max_px"])
                    image=path/record["image"]
                    image.parent.mkdir(parents=True,exist_ok=True)
                    if not rv.complete_png(image):
                        temp=image.with_suffix(".pending.png")
                        scene.render.filepath=str(temp)
                        assert "FINISHED" in bpy.ops.render.render(write_still=True) and rv.complete_png(temp),temp
                        temp.replace(image)
                    images[image.relative_to(HERE).as_posix()]=sha256(image.read_bytes()).hexdigest()
        print(split,name,len(images),flush=True)
    assert all(rig==next(iter(rigs.values())) for rig in rigs.values())
    write(HERE/"captures"/f"{split}.json",dict(manifest=sha256(source.read_bytes()).hexdigest(),
          rigs=rigs,images=images,projection_max_px=maximum))


if __name__=="__main__":
    for split in (sys.argv[sys.argv.index("--")+1:] if "--" in sys.argv else RIGS):
        render(split)
