"""Export the same three photos and two unmodified selected predictions."""

import argparse
import json
from pathlib import Path
import shutil
import sys


HERE = Path(__file__).resolve().parent
TRAINING = HERE.parent
HEIGHT = TRAINING / "support_height_study"
CAPTURES = TRAINING / "local_contact_study"
DEFAULT_CASE = "local_val_01_family_01_a_base"
DEFAULT_SEED = 343702
GROUPS = ("control", "anchor")
TITLES = {"control": "对照组 C", "anchor": "支撑脚绝对落点组"}


def scene_obj(folder, asset):
    """Export metre-scale Z-up vertices without applying a mesh transform."""
    import numpy as np
    from furniture import parts_mesh

    with np.load(folder / "mesh.npz", allow_pickle=False) as body:
        vertices, faces = body["vertices"], body["faces"]
    floor_z = asset["floor_z"]
    floor = [(-1.5, -1.5, floor_z), (1.5, -1.5, floor_z), (1.5, 1.5, floor_z), (-1.5, 1.5, floor_z)]
    parts = [
        ("SMPL-X", vertices, faces),
        ("Registered-furniture", *parts_mesh(asset["collision_boxes"])),
        ("Ground", floor, [(0, 1, 2, 3)]),
    ]
    path = folder / "scene.obj"
    offset = 1
    with path.open("w", encoding="ascii") as stream:
        stream.write("# Azimuth, Z-up metres\n")
        for name, points, polygons in parts:
            stream.write(f"o {name}\n")
            for x, y, z in points:
                stream.write(f"v {x:.9f} {y:.9f} {z:.9f}\n")
            for polygon in polygons:
                stream.write("f " + " ".join(str(int(i) + offset) for i in polygon) + "\n")
            offset += len(points)

    lines = path.read_text(encoding="ascii").splitlines()
    actual = np.asarray([[float(x) for x in line.split()[1:]]
                         for line in lines if line.startswith("v ")])
    expected = np.concatenate([points for _, points, _ in parts])
    np.testing.assert_allclose(actual, expected, atol=1e-9, rtol=0.)
    assert sum(line.startswith("f ") for line in lines) == sum(len(x[2]) for x in parts)


def export_panel(seed, case, preview=False):
    sys.path.insert(0, str(HEIGHT))
    import torch
    from PIL import Image, ImageDraw, ImageFont
    from training import Pilot, prepare
    from bar_metrics import joint_ok, physical
    from demo_evidence import projection
    from direct_data import labels
    from direct_model import BASE, digest, feet, model_inputs, read, write
    from freedom import assess_single

    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    runtime, source, norm = model_inputs()
    data, _ = prepare(runtime)
    replay = Pilot(runtime, source, norm, data, seed, "C")
    fixed = data["fixed_val"]
    index = next(i for i, item in enumerate(fixed.items) if item["row"]["id"] == case)
    item = fixed.items[index]
    row = item["row"]
    look = item["look"]
    views = CAPTURES / "captures" / look / "cases" / case / "views"
    registration = read(views / "registration.json")
    furniture = CAPTURES / "furniture" / row["furniture"]
    asset = feet.geometry(furniture)
    assert registration["furniture"] == asset["id"] == row["furniture"]
    cameras = sorted(read(views / "cameras.json"), key=lambda x: x["id"])
    assert len(cameras) == fixed.tokens.shape[1] == 3
    input_files = ["registration.json", "cameras.json"] + [x["image"] for x in cameras]
    receipts = read(TRAINING / "crossbar_response_study" / "prepared.json")["data_receipt"]
    input_digests = {name: digest(views / name) for name in input_files}
    assert all(receipts[str(views / name)] == value for name, value in input_digests.items())
    records = feet.local_cameras(cameras, registration["world_from_furniture"])
    _, _, reference, _ = labels(CAPTURES, row)
    torch.testing.assert_close(torch.as_tensor(reference), fixed.joints[index], atol=2e-6, rtol=0.)
    photos = []
    for camera in records:
        with Image.open(views / camera["image"]) as photo:
            photos.append(photo.convert("RGB"))
        assert photos[-1].size == (camera["width"], camera["height"])

    width, height = photos[0].size
    assert all(photo.size == (width, height) for photo in photos)
    label_height = 38
    panel = Image.new("RGB", (width * 3, 3 * (height + label_height)), (23, 31, 41))
    draw = ImageDraw.Draw(panel)
    font = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 20)
    draw.text((12, 5), "同组三张输入图及已知支撑状态、脚底高度      青色为参考关节，橙色为预测关节      离地负值表示穿地",
              font=font, fill=(247, 247, 249))
    for column, photo in enumerate(photos):
        panel.paste(photo, (width * column, label_height))
    destination = HERE / "demo"
    checks = {}
    result_root, source_groups = (HEIGHT, ("B", "C")) if preview else (HERE, GROUPS)
    for section, (group, source_group) in enumerate(zip(GROUPS, source_groups, strict=True), 1):
        folder = result_root / "results" / source_group / f"seed_{seed}"
        report = folder / "selected.json"
        run = read(folder / "run.json")
        step = run["selected"]["step"]
        assert run["history"][-1]["step"] == 360 and run["seed"] == seed
        assert replay.parent_sha == run["parent_sha256"]
        weight = folder / "selected.pt"
        assert digest(weight) == run["selected"]["sha256"]
        recorded = read(report)["fixed_val"]["cases"][index]
        assert (recorded["id"], recorded["look"], recorded["asset"]) == (case, look, asset["id"])
        prediction = torch.tensor(recorded["raw_69"])
        assert prediction.shape == (69,) and torch.isfinite(prediction).all()
        replay.head.load_state_dict(torch.load(weight, weights_only=True, map_location="cpu"))
        with torch.no_grad():
            decoded = replay.emit("fixed_val")[index]
        torch.testing.assert_close(decoded, prediction, atol=2e-6, rtol=0.)
        metrics = assess_single(runtime, norm, fixed, index, prediction)
        q, t = torch.tensor(metrics["pose"]), torch.tensor(metrics["translation"])
        for field in ("floor_hit", "furniture_hit", "projection_px"):
            assert abs(metrics[field] - recorded[field]) <= 1e-5, field
        for field in ("collision_free", "seat_supported", "planted", "crossbar_collision"):
            assert metrics[field] == recorded[field], field
        for field in ("pose", "translation", "joints"):
            torch.testing.assert_close(torch.as_tensor(metrics[field]), torch.as_tensor(recorded[field]),
                                       atol=2e-6, rtol=0.)
        if not preview:
            BASE.base.shared.lift.export(destination / group, runtime.body, q, t)
            scene_obj(destination / group, asset)

        feet_mm = metrics["metrics"]["feet_mm"]
        measurements = dict(body_floor_penetration_mm=metrics["floor_hit"], feet_mm=feet_mm,
                            seat_gap_mm=metrics["seat_gap_mm"], crossbar=metrics["crossbar_collision"],
                            collision_free=metrics["collision_free"], physical=physical(metrics),
                            joints_and_contact=joint_ok(metrics), support_feet_pass=metrics["planted"],
                            coarse_action=metrics["metrics"]["good"], projection_px=metrics["projection_px"])
        checks[group] = dict(selected_step=step, selected_weight_sha256=run["selected"]["sha256"], report_sha256=digest(report),
                             raw_69=recorded["raw_69"], **measurements)
        top = section * (height + label_height)
        title = (f"{TITLES[group]}（第 {step} 步）    左、右脚底离地  {feet_mm[0]:+.2f} / {feet_mm[1]:+.2f} mm"
                 f"    |    穿地深度  {metrics['floor_hit']:.2f} mm")
        draw.text((12, top + 5), title, font=font, fill=(247, 247, 249))
        for column, (photo, camera) in enumerate(zip(photos, records, strict=True)):
            overlay = projection(photo.copy(), camera, reference[:22], metrics["joints"])
            panel.paste(overlay, (width * column, top + label_height))

    if not preview:
        target = destination / "inputs"
        (target / "images").mkdir(parents=True, exist_ok=True)
        for name in input_files:
            shutil.copyfile(views / name, target / name)
            assert input_digests[name] == digest(target / name)
        target_furniture = target / "furniture"
        target_furniture.mkdir(exist_ok=True)
        for name in ("furniture.json", asset["mesh"]):
            shutil.copyfile(furniture / name, target_furniture / name)
            assert receipts[str(furniture / name)] == digest(target_furniture / name)
        panel.save(destination / "projection.png")
        with Image.open(destination / "projection.png") as saved:
            assert saved.size == panel.size
        write(destination / "case.json", dict(
            id=case, seed=seed, checkpoint="validation-selected", look=look, asset=asset["id"],
            furniture_archive=furniture.relative_to(TRAINING).as_posix(),
            condition="Original matching photos and known reference support and height; meshes were not adjusted.",
            reference_support_sides=fixed.support[case],
            reference_pad_heights_mm=(1000 * replay.ref_heights["fixed_val"][index]).tolist(),
            selection="Fixed validation case and seed specified before seeing experiment scores.",
            inputs_sha256=input_digests, checks=checks))
    print("preview" if preview else "export", case, seed, flush=True)
    for group, check in checks.items():
        print(group, {k: v for k, v in check.items() if k != "raw_69"}, flush=True)


def export_blender():
    import bpy
    import numpy as np

    sys.path.insert(0, str(TRAINING / "multifurniture_study"))
    from render_cases import export_demo

    destination = HERE / "demo"
    case = json.loads((destination / "case.json").read_text(encoding="utf-8"))
    assert case["condition"].startswith("Original matching photos")
    furniture = destination / "inputs" / "furniture"
    review_camera = None
    for group in GROUPS:
        mesh = destination / group / "mesh.npz"
        scene_file = destination / group / "scene.blend"
        export_demo(mesh, furniture, scene_file)
        assert Path(bpy.data.filepath).resolve() == scene_file
        with np.load(mesh, allow_pickle=False) as geometry:
            expected = geometry["vertices"]
            faces = geometry["faces"]
            assert expected.shape == (10475, 3) and np.isfinite(expected).all()
        actors = [obj for obj in bpy.context.scene.objects
                  if obj.type == "MESH" and len(obj.data.vertices) == len(expected)]
        assert len(actors) == 1
        np.testing.assert_array_equal([tuple(poly.vertices) for poly in actors[0].data.polygons], faces)
        assert len(bpy.data.collections["Registered furniture"].objects) > 0
        print(group, "scene reread and mesh verified", flush=True)
        scene = bpy.context.scene
        if review_camera is None:
            review_camera = (scene.camera.matrix_world.copy(), scene.camera.data.ortho_scale)
        else:
            scene.camera.matrix_world, scene.camera.data.ortho_scale = review_camera
        scene.render.engine = "BLENDER_WORKBENCH"
        scene.display.shading.color_type = "MATERIAL"
        scene.display.shading.light = "STUDIO"
        scene.display.shading.show_shadows = True
        scene.display.shading.show_cavity = True
        w, h = scene.render.resolution_x, scene.render.resolution_y
        ratio = min(640 / w, 480 / h)
        scene.render.resolution_x, scene.render.resolution_y = round(w * ratio), round(h * ratio)
        scene.render.resolution_percentage = 100
        scene.render.image_settings.file_format = "PNG"
        review = scene_file.with_name("mesh_view.png")
        scene.render.filepath = str(review)
        bpy.ops.render.render(write_still=True)
        assert review.is_file() and review.stat().st_size > 10000


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preview", action="store_true", help="Dry-run with archived weights and no output files")
    parser.add_argument("--blender", action="store_true")
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:])
    if args.blender:
        export_blender()
    else:
        export_panel(DEFAULT_SEED, DEFAULT_CASE, args.preview)
