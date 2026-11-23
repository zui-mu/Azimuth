"""Export one matched holdout with the same validation-selected seed across groups."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
DEMO = HERE / "demo"
MODES = ("control", "shin", "shin_pair")
TITLES = {
    "control": "Control",
    "shin": "Shin surface",
    "shin_pair": "Shin surface + paired supervision",
}


def panel():
    from PIL import Image, ImageDraw, ImageFont
    import torch

    from bar_data import RESULTS, captures, engine, matched
    from bar_metrics import joint_ok, measure, physical
    from assess_bar import load
    from contact_model import with_geometry
    from demo_evidence import projection
    from direct_model import BASE, digest, read, write

    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    locked_path = RESULTS / "selection.json"
    locked = read(locked_path)
    seed = locked["modes"]["shin_pair"]["representative"]["seed"]
    evaluation_path = RESULTS / "evaluation.json"
    evaluated = read(evaluation_path)
    assert digest(locked_path) == evaluated["selection_sha256"]
    assert all(digest(HERE / name) == stamp for name, stamp in locked["scripts"].items())
    runtime, source, norm, locator = engine()
    raw, _, _ = captures(runtime, locator, ((HERE, "blind"),))[0]
    data = with_geometry(raw)
    evidence = {}
    rows = {}
    for mode in MODES:
        record = next(row for row in locked["modes"][mode]["trials"] if row["seed"] == seed)
        if record["sha256"] == locked["modes"][mode]["representative"]["sha256"]:
            output = evaluated["representatives"][mode]
        else:
            output = measure(runtime, load(runtime, source, norm, record), norm, data)
        rows[mode] = output["cases"]
        evidence[mode] = {"weight_sha256": record["sha256"], "selected_step": record["step"]}
        assert output["all"]["all_requirements"] == evaluated["seeds"][str(seed)][mode]["selected"]["joint"]
        assert output["all"]["pose"]["physical"] == evaluated["seeds"][str(seed)][mode]["selected"]["physical"]

    def priority(pair):
        a, b = pair
        both = lambda mode, gate: gate(rows[mode][a]) and gate(rows[mode][b])
        def improved(mode):
            avoided = rows["control"][b]["crossbar_collision"] and not rows[mode][b]["crossbar_collision"]
            return (
                both(mode, joint_ok) and not both("control", joint_ok),
                both(mode, physical) and not both("control", physical),
                avoided and physical(rows[mode][b]),
                avoided,
                joint_ok(rows["control"][a]) and all(rows[key][b]["crossbar_collision"] for key in MODES),
                both(mode, joint_ok),
                both(mode, physical),
                physical(rows[mode][b]),
                not rows[mode][b]["crossbar_collision"],
                sum(rows["control"][i]["metrics"]["mean_joint_mm"] - rows[mode][i]["metrics"]["mean_joint_mm"]
                    for i in (a, b)),
            )
        return max(improved(mode) for mode in ("shin", "shin_pair"))

    picked = max(matched(data)["conflict"].tolist(), key=priority)
    results = []
    font = ImageFont.truetype("C:/Windows/Fonts/segoeui.ttf", 18)
    DEMO.mkdir(exist_ok=True)
    for index, variant in zip(picked, ("a", "b"), strict=True):
        item = data.items[index]
        row = item["row"]
        assert row["variant"] == variant
        asset = data.assets[row["furniture"]]
        images = []
        for camera in item["records"]:
            with Image.open(item["folder"] / camera["image"]) as photo:
                images.append(photo.convert("RGB"))
        width, height = images[0].size
        title_height = 38
        image = Image.new("RGB", (3 * width, 4 * (height + title_height)), (21, 29, 41))
        draw = ImageDraw.Draw(image)
        checks = {}
        for position, key in enumerate(("input", *MODES)):
            top = position * (height + title_height)
            if key == "input":
                title = f"Layout {variant.upper()}   {row['action']}   cyan: reference    orange: predicted"
            else:
                prediction = rows[key][index]
                q = torch.tensor(prediction["pose"])
                t = torch.tensor(prediction["translation"])
                measurement, joints = runtime.measurement(q, t, asset)
                assert BASE.clear(measurement) == prediction["collision_free"]
                torch.testing.assert_close(joints[:22], torch.tensor(prediction["joints"]), atol=2e-6, rtol=0.)
                BASE.base.shared.lift.export(DEMO / variant / key, runtime.body, q, t)
                bar = "geometry_crossbar"
                checks[key] = dict(
                    action=prediction["metrics"]["good"], physical=physical(prediction), joint=joint_ok(prediction),
                    crossbar_collision=prediction["crossbar_collision"],
                    crossbar_triangles=measurement["intersecting_triangles_by_component"][bar],
                    crossbar_penetration_mm=measurement["sampled_penetration_mm_by_component"][bar],
                    feet_mm=prediction["metrics"]["feet_mm"], seat_mm=prediction["seat_gap_mm"],
                    floor_penetration_mm=prediction["floor_hit"], raw_69=prediction["raw_69"],
                )
                assert len(checks[key]["raw_69"]) == 69
                hit = "hit" if checks[key]["crossbar_collision"] else "clear"
                passed = "pass" if checks[key]["joint"] else "fail"
                title = f"{TITLES[key]} (step {evidence[key]['selected_step']})     crossbar: {hit}     joint check: {passed}"
            draw.text((12, top + 9), title, font=font, fill=(250, 250, 250))
            for column, (camera, photo) in enumerate(zip(item["records"], images, strict=True)):
                view = photo if key == "input" else projection(photo, camera, data.joints[index, :22], prediction["joints"])
                image.paste(view, (width * column, top + title_height))
        image.save(DEMO / f"projection_{variant}.png")
        results.append(dict(id=row["id"], matched_id=row["matched_id"], look=item["look"], asset=asset["id"],
                            variant=variant, reference_feet_mm=row["height_mm"], checks=checks))
    assert results[0]["matched_id"] == results[1]["matched_id"] and results[0]["look"] == results[1]["look"]
    write(DEMO / "case.json", dict(seed=seed, selected_for="Illustrative blind case, prioritizing joint and physical "
         "gains or crossbar clearance, otherwise showing a passing layout A and a persistent crossbar hit in B. Both layouts retain their original three photos. The seed was fixed "
         "by the shin_pair validation representative.", selection_sha256=digest(locked_path),
         evaluation_sha256=digest(evaluation_path), weights=evidence, layouts=results))
    print("Selected", results[0]["matched_id"], results[0]["look"], "seed", seed, flush=True)
    for layout in results:
        print(layout["variant"], {group: (check["crossbar_triangles"], check["physical"], check["joint"])
                                  for group, check in layout["checks"].items()}, flush=True)


def blender():
    sys.path.insert(0, str(HERE.with_name("multifurniture_study")))
    import bpy
    import numpy as np

    from render_cases import export_demo, read

    record = read(DEMO / "case.json")
    for variant in record["layouts"]:
        asset = HERE / "furniture" / variant["asset"]
        for mode in MODES:
            folder = DEMO / variant["variant"] / mode
            scene = folder / "scene.blend"
            export_demo(folder / "mesh.npz", asset, scene)
            with np.load(folder / "mesh.npz") as mesh:
                assert mesh["vertices"].shape == (10475, 3)
            assert bpy.data.filepath == str(scene)
            assert len([obj for obj in bpy.context.scene.objects
                        if obj.type == "MESH" and len(obj.data.vertices) == 10475]) == 1
            print("reopened", scene, "10475 vertices", flush=True)


if __name__ == "__main__":
    (blender if "--blender" in sys.argv else panel)()





