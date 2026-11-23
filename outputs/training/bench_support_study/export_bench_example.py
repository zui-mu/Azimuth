"""Export the measured meshes for a matched blind triplet."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
GROUPS = ("C", "original_data", "bench_data")
DISPLAY = ("Original C", "Continued C · original dataset", "Continued C · added bench examples")


def run():
    from PIL import Image, ImageDraw, ImageFont
    import torch

    from bench_data import ORIGINAL
    from direct_model import BASE, decode, digest, feet, loaded, model_inputs, read, write
    from demo_evidence import projection
    from assess_bench import checkpoint
    from direct_data import labels

    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    selection = HERE / "results/selection.json"
    report = read(HERE / "results/evaluation.json")
    assert report["weights_sha256"] == digest(selection)
    rows = [report["blind"][mode]["cases"] for mode in GROUPS]
    candidates = list(zip(*rows, strict=True))
    answers = max(candidates, key=lambda trio: (
        trio[2]["complete"] and not trio[1]["complete"] and not trio[0]["complete"],
        trio[2]["complete"] and not trio[1]["complete"],
        trio[2]["planted"] and not trio[1]["planted"],
        trio[1]["floor_hit"] - trio[2]["floor_hit"],
    ))
    case, look, name = (answers[0][k] for k in ("id", "look", "asset"))
    sample = HERE / "captures" / look / "cases" / case / "views"
    asset = feet.geometry(HERE / "furniture" / name)
    runtime, source, normal = model_inputs()
    start = read(ORIGINAL / "results/selection.json")["results"]["C"]["representative"]
    picks = read(selection)["modes"]
    nets = [loaded(source, start, "C"), *(checkpoint(source, picks[k]["representative"]) for k in GROUPS[1:])]
    registration = read(sample / "registration.json")
    records = sorted(read(sample / "cameras.json"), key=lambda x:x["id"])
    cameras = feet.local_cameras(records, registration["world_from_furniture"])
    tokens = runtime.tokens(sample, cameras, asset)[None]
    row = next(r for r in read(HERE / "references/blind.json")["examples"] if r["id"] == case)
    gold = labels(HERE, row)[2][:22]
    output = HERE / "demo"
    image = Image.new("RGB", (1536, 1700), (23, 31, 39))
    draw = ImageDraw.Draw(image)
    font = ImageFont.truetype("C:/Windows/Fonts/segoeui.ttf", 18)
    draw.text((12, 9), "Reference joints", font=font, fill=(15, 215, 240))
    draw.text((178, 9), "Predicted joints", font=font, fill=(250, 112, 43))
    for i, (name, title) in enumerate(zip(("input", *GROUPS), ("Three input views", *DISPLAY), strict=True)):
        top = 33 + 416 * i
        if i:
            answer = answers[i-1]
            with torch.no_grad():
                q, t, raw = decode(nets[i-1], tokens, normal)
                measure, _ = runtime.measurement(q[0], t[0], asset)
            torch.testing.assert_close(raw[0], torch.tensor(answer["raw_69"]), rtol=0, atol=3e-6)
            assert BASE.clear(measure) == answer["collision_free"]
            BASE.base.shared.lift.export(output / name, runtime.body, q[0], t[0])
            title += f"    Floor penetration {answer['floor_hit']:.2f} mm"
        draw.text((12, top + 2), title, font=font, fill=(248, 248, 248))
        for col, (camera, record) in enumerate(zip(cameras, records, strict=True)):
            with Image.open(sample / record["image"]) as photo:
                frame = photo.convert("RGB")
            if i:
                frame = projection(frame, camera, gold, answers[i-1]["joints"])
            image.paste(frame, (col * 512, top + 28))
    image.save(output / "projection.png")
    write(output / "example.json", dict(id=case, look=look, asset=asset["id"], groups=dict(zip(GROUPS, answers, strict=True))))
    print("exported", case, look, flush=True)


def export_blender():
    sys.path.insert(0, str(HERE.with_name("multifurniture_study")))
    from render_cases import export_demo, read

    output = HERE / "demo"
    asset = read(output / "example.json")["asset"]
    for group in GROUPS:
        export_demo(output / group / "mesh.npz", HERE / "furniture" / asset, output / group / "scene.blend")


if __name__ == "__main__":
    if "--blender" in sys.argv:
        export_blender()
    else:
        run()
