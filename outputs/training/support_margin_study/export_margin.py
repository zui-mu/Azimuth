"""Compare the three direct meshes on the same double-support input."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
GROUPS = ("control", "planted_margin", "seat_margin")


def export():
    import torch
    from PIL import Image, ImageDraw, ImageFont
    from margin_model import PARENT, RESULTS, checkpoint, previous, sources
    from evidence_data import BASE, feet, labels
    from direct_model import digest, model_inputs, read, write
    from demo_evidence import projection
    from assess_margin import evaluate, replay
    from pose_evidence import conditioned, load_locator

    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    evaluation = read(RESULTS / "evaluation.json")
    assert digest(RESULTS / "selection.json") == evaluation["selection_sha256"]
    locked = read(RESULTS / "selection.json")["modes"]
    seed = locked["control"]["representative"]["seed"]
    records = {key: next(row for row in locked[key]["trials"] if row["seed"] == seed) for key in GROUPS}
    locator_path = previous.amplitude.mix.seat.follow.EVIDENCE / "results/locator_selection.json"
    assert digest(locator_path) == read(PARENT)["locator_sha256"]
    runtime, source, norm = model_inputs()
    data, _, observed = replay(runtime, load_locator(read(locator_path)), HERE)
    inputs = conditioned(data, observed["trained_locator"])
    starting = sources()
    test = {key: evaluate(runtime, checkpoint(source, record, starting), norm, inputs)
            for key, record in records.items()}
    assert all(test[k]["all"] == evaluation["seeds"][str(seed)]["scores"][k]["all"] for k in GROUPS)
    refs = {r["id"]: r for r in read(HERE / "references/blind.json")["examples"]}

    def physical(row):
        return row["collision_free"] and row["seat_supported"]

    candidates = [rows for rows in zip(*(test[key]["cases"] for key in GROUPS), strict=True)
                  if len(inputs.support[rows[0]["id"]]) == 2]
    selected = max(candidates, key=lambda rows: (
        not physical(rows[0]) and physical(rows[1]),
        rows[0]["floor_hit"] > .1 and rows[1]["floor_hit"] <= .1,
        rows[1]["metrics"]["good"],
        rows[0]["floor_hit"] - rows[1]["floor_hit"]))
    initial = selected[0]
    case, look = initial["id"], initial["look"]
    assert all((row["id"], row["look"]) == (case, look) for row in selected)
    room = HERE / "captures" / look / "cases" / case / "views"
    cameras = sorted(read(room / "cameras.json"), key=lambda row:row["id"])
    cameras = feet.local_cameras(cameras, read(room / "registration.json")["world_from_furniture"])
    target = labels(HERE, refs[case])[2][:22]
    asset = feet.geometry(HERE / "furniture" / initial["asset"])
    out = HERE / "demo"
    out.mkdir(exist_ok=True)
    panel = Image.new("RGB", (1536, 1678), (23, 30, 39))
    draw = ImageDraw.Draw(panel)
    font = ImageFont.truetype("C:/Windows/Fonts/segoeui.ttf", 21)
    draw.text((14, 4), "Cyan: reference joints       Orange: model prediction", font=font, fill=(230, 234, 237))
    checks = {}
    titles = ("Equal-step control", "Planted-sole margin", "Seat margin")
    panels = [("inputs", "Three input views", None), *zip(GROUPS, titles, selected, strict=True)]
    for i, (key, title, row) in enumerate(panels):
        top = 30+412*i
        if row is not None:
            q, t = torch.tensor(row["pose"]), torch.tensor(row["translation"])
            metrics, joints = runtime.measurement(q, t, asset)
            torch.testing.assert_close(joints[:22], torch.tensor(row["joints"]), atol=2e-6, rtol=0.)
            assert BASE.clear(metrics) == row["collision_free"]
            BASE.base.shared.lift.export(out / key, runtime.body, q, t)
            values = BASE.foot_heights(metrics).tolist()
            checks[key] = dict(sole_mm=values, floor_penetration_mm=row["floor_hit"], seat_mm=row["seat_gap_mm"],
                               physical=physical(row), mesh=row["collision_free"], action=row["metrics"]["good"])
            title += f"    L/R sole gap {values[0]:.1f} / {values[1]:.1f} mm"
        draw.text((14, top), title, font=font, fill=(245, 246, 250))
        for col, cam in enumerate(cameras):
            with Image.open(room / cam["image"]) as source:
                photo = source.convert("RGB")
            panel.paste(projection(photo, cam, target, row["joints"]) if row is not None else photo,
                        (512*col, top+27))
    panel.save(out / "projection.png")
    write(out / "case.json", dict(id=case, action=initial["action"], look=look, asset=asset["id"], seed=seed,
          reference_mm=refs[case]["height_mm"], checks=checks))


def blender():
    import bpy
    import numpy as np
    sys.path.insert(0, str(HERE.with_name("multifurniture_study")))
    from render_cases import export_demo, read

    demo = HERE / "demo"
    asset = HERE / "furniture" / read(demo / "case.json")["asset"]
    for key in GROUPS:
        rel = demo / key
        file = rel / "scene.blend"
        export_demo(rel / "mesh.npz", asset, file)
        bpy.ops.wm.open_mainfile(filepath=str(file))
        with np.load(rel / "mesh.npz") as run:
            want = len(run["vertices"])
        matches = [obj for obj in bpy.context.scene.objects if obj.type == "MESH" and len(obj.data.vertices) == want]
        assert len(matches) == 1 and want == 10475
        print(key, "reopened", want, "body vertices", flush=True)


if __name__ == "__main__":
    if "--blender" in sys.argv:
        blender()
    else:
        export()
