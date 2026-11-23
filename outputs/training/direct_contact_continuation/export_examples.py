"""Show a gain and a regression from the locked, one-pass blind predictions."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
GROUPS = ("C", "original_loss", "clearance")
EXAMPLES = {
    "bed_gain": ("bed_contact_holdout_02_base", "plain"),
    "bench_regression": ("bench_contact_holdout_03_left", "varied"),
}


def materialize():
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont
    import torch

    from continue_contact import PRIOR, RESULTS, checkpoint, digest, loaded, model_inputs, read, write
    from direct_model import BASE, decode, feet
    from demo_evidence import projection

    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    decision = RESULTS / "selection.json"
    evaluation = read(RESULTS / "evaluation.json")
    assert evaluation["selection_sha256"] == digest(decision)
    selection = read(decision)
    blind = evaluation["blind"]
    runtime, source, normal = model_inputs()
    start = read(PRIOR / "results/selection.json")["results"]["C"]["representative"]
    models = {"C": loaded(source, start, "C")}
    models.update({key: checkpoint(source, selection["profiles"][key]["representative"])
                   for key in GROUPS[1:]})
    font = ImageFont.truetype("C:/Windows/Fonts/segoeui.ttf", 18)
    metadata = {}
    for name, (case, look) in EXAMPLES.items():
        rows = {key: next(row for row in blind[key]["cases"] if (row["id"], row["look"]) == (case, look))
                for key in GROUPS}
        sample = HERE / "captures" / look / "cases" / case / "views"
        destination = HERE / "demo" / name
        asset = feet.geometry(HERE / "furniture" / rows["C"]["asset"])
        registration = read(sample / "registration.json")
        raw_cameras = sorted(read(sample / "cameras.json"), key=lambda camera: camera["id"])
        cameras = feet.local_cameras(raw_cameras, registration["world_from_furniture"])
        tokens = runtime.tokens(sample, cameras, asset)[None]
        reference = HERE / "references/cases" / case / "reference/mesh.npz"
        with np.load(reference, allow_pickle=False) as array:
            gold = array["joints_m"][:22].copy()
        canvas = Image.new("RGB", (1536, 1700), (23, 31, 39))
        draw = ImageDraw.Draw(canvas)
        draw.text((12, 9), "Reference joints", font=font, fill=(15, 215, 240))
        draw.text((176, 9), "Predicted joints", font=font, fill=(250, 112, 43))
        for index, key in enumerate(("input", *GROUPS)):
            top = 33 + 416 * index
            caption = {"input": "Input photos", "C": "Original C", "original_loss": "Continued C",
                       "clearance": "Continued C with 1.2 mm training clearance"}[key]
            if key != "input":
                with torch.no_grad():
                    pose, translation, raw = decode(models[key], tokens, normal)
                    check, _ = runtime.measurement(pose[0], translation[0], asset)
                row = rows[key]
                np.testing.assert_allclose(raw[0].numpy(), row["raw_69"], atol=3e-6, rtol=0)
                assert BASE.clear(check) == row["collision_free"]
                BASE.base.shared.lift.export(destination / key, runtime.body, pose[0], translation[0])
                caption += f"   Ground penetration {row['floor_hit']:.2f} mm"
            draw.text((12, top + 2), caption, font=font, fill=(248, 248, 248))
            for i, (camera, original) in enumerate(zip(cameras, raw_cameras, strict=True)):
                with Image.open(sample / original["image"]) as source:
                    panel = source.convert("RGB")
                if key != "input":
                    panel = projection(panel, camera, gold, rows[key]["joints"])
                canvas.paste(panel, (512 * i, top + 28))
        canvas.save(destination / "projection.png")
        metadata[name] = dict(id=case, asset=rows["C"]["asset"], look=look)
    write(HERE / "demo/choices.json", metadata)


def export_blender():
    sys.path.insert(0, str(HERE.with_name("multifurniture_study")))
    from render_cases import export_demo, read

    for name, case in read(HERE / "demo/choices.json").items():
        destination = HERE / "demo" / name
        for key in GROUPS:
            export_demo(destination / key / "mesh.npz", HERE / "furniture" / case["asset"],
                        destination / key / "scene.blend")


if __name__ == "__main__":
    if "--blender" in sys.argv:
        export_blender()
    else:
        materialize()
