"""Render the matched leg-lift cases with fixed calibrated cameras."""

import argparse
import json
import re
import sys
from hashlib import sha256
from math import cos, radians, sin
from pathlib import Path
from time import perf_counter

import bpy
import numpy as np


def camera_specs():
    # Positive yaw looks from the sitter's right. Both groups cover both sides.
    settings = (
        ("train_near_left", "train", -25, 2, 2.24, 31),
        ("train_front", "train", 0, 5, 2.18, 31),
        ("train_near_right", "train", 30, 8, 2.25, 32),
        ("train_oblique_left", "train", -46, 14, 2.34, 31),
        ("train_oblique_right", "train", 50, 19, 2.40, 32),
        ("train_side_left", "train", -83, 10, 2.20, 29),
        ("train_side_right", "train", 83, 3, 2.33, 31),
        ("train_high_left", "train", -17, 27, 2.52, 36),
        ("train_low_right", "train", 15, -3, 2.26, 30),
        ("holdout_left", "holdout", -58, 7, 2.27, 31),
        ("holdout_front", "holdout", 21, 14, 2.49, 35),
        ("holdout_right", "holdout", 76, 17, 2.31, 32),
    )
    target = [0., .16, .235]
    for name, split, azimuth, elevation, distance, lens in settings:
        yaw, pitch = radians(azimuth), radians(elevation)
        offset = [distance * cos(pitch) * sin(yaw),
                  distance * cos(pitch) * cos(yaw),
                  distance * sin(pitch)]
        yield {
            "id": name, "split": split, "target": target,
            "location": [origin + move for origin, move in zip(target, offset, strict=True)],
            "azimuth_deg": azimuth, "elevation_deg": elevation, "distance_m": distance,
            "lens_mm": lens, "roll_deg": 0., "framing": "whole",
        }


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def case_ids(dataset):
    examples = json.loads((dataset / "examples.json").read_text(encoding="utf-8"))["examples"]
    names = [example["id"] for example in examples]
    if not names or len(names) != len(set(names)) or any(
        not re.fullmatch(r"[a-zA-Z0-9_-]+", name) for name in names
    ):
        raise ValueError("Expected distinct case IDs with alphanumerics, hyphens or underscores")
    return names


def check_full_mesh(record, vertices):
    camera_vertices = vertices @ np.asarray(record["R"]).T + record["t"]
    if camera_vertices[:, 2].min() <= .03:
        raise ValueError(f"{record['id']} crosses the camera near plane")
    homogeneous = camera_vertices @ np.asarray(record["K"]).T
    pixels = homogeneous[:, :2] / homogeneous[:, 2:]
    lower, upper = pixels.min(axis=0), pixels.max(axis=0)
    margin = float(np.minimum(lower, [record["width"], record["height"]] - upper).min())
    height = float(upper[1] - lower[1])
    if margin < 3 or height < 75:
        raise ValueError(f"{record['id']} has {margin:.2f}px margin and {height:.2f}px body height")
    return {"minimum_border_px": margin, "body_height_px": height}


def run(project, dataset, engine):
    sys.path.insert(0, str(project / "code" / "blender"))
    from export_scene import add_human, chair_signature, load_mesh
    from render_views import apply_camera, check_projection, complete_png, configure, write_json

    names = case_ids(dataset)
    source = project / "model" / "chair.blend"
    bpy.ops.wm.open_mainfile(filepath=str(source))
    scene = bpy.context.scene
    configure(scene, engine, 8)
    if engine == "BLENDER_WORKBENCH":
        scene.display.render_aa = "8"
        scene.display.shading.color_type = "MATERIAL"
        scene.display.shading.light = "STUDIO"
        scene.display.shading.show_shadows = True
        scene.display.shading.show_cavity = True
    bpy.context.view_layer.update()
    original_chair = chair_signature()

    data = bpy.data.cameras.new("Lift study lens")
    data.type = "PERSP"
    data.sensor_fit = "HORIZONTAL"
    data.sensor_width = 36.
    data.clip_start, data.clip_end = .03, 100.
    camera = bpy.data.objects.new("Lift study camera", data)
    scene.collection.objects.link(camera)
    scene.camera = camera
    specs = list(camera_specs())
    records = [{**apply_camera(camera, spec), "split": spec["split"]} for spec in specs]

    paths = {name: dataset / "cases" / name / "reference" / "mesh.npz" for name in names}
    actors, checks = {}, {}
    topology = None
    for name, path in paths.items():
        vertices, faces = load_mesh(path)
        if topology is None:
            topology = faces
        if not np.array_equal(faces, topology):
            raise ValueError(f"Triangle topology differs for {name}")
        with np.load(path, allow_pickle=False) as mesh:
            joints = np.asarray(mesh["joints_m"], dtype=float)
        if joints.shape != (55, 3) or not np.isfinite(joints).all():
            raise ValueError(f"Invalid reference joints for {name}")
        actors[name] = vertices
        checks[name] = {}
        for spec, record in zip(specs, records, strict=True):
            apply_camera(camera, spec)
            checked = check_projection(scene, camera, record, np.vstack((joints, vertices[::50])))
            if checked["joint_in_frame_count"] != len(joints):
                raise ValueError(f"Incomplete joint framing at {name}/{record['id']}")
            checks[name][record["id"]] = {**checked, **check_full_mesh(record, vertices)}

    plan_path = dataset / "capture_plan.json"
    plan = {
        "camera_records": records,
        "render_engine": engine,
        "samples": 8,
        "blender_version": bpy.app.version_string,
        "chair_sha256": digest(source),
        "examples_sha256": digest(dataset / "examples.json"),
        "reference_mesh_sha256": {name: digest(path) for name, path in paths.items()},
        "recipe_sha256": digest(Path(__file__).resolve()),
    }
    if plan_path.exists() and json.loads(plan_path.read_text(encoding="utf-8")) != plan:
        raise ValueError("Existing plan differs from this capture. Use a new dataset directory.")
    write_json(plan_path, plan)

    started = perf_counter()
    hashes = {}
    actor = add_human(scene, actors[names[0]], topology)
    total = len(names) * len(records)
    for name, vertices in actors.items():
        actor.data.vertices.foreach_set("co", vertices.ravel())
        actor.data.update()
        capture = dataset / "cases" / name / "views"
        (capture / "images").mkdir(parents=True, exist_ok=True)
        write_json(capture / "cameras.json", records)
        for spec, record in zip(specs, records, strict=True):
            if {**apply_camera(camera, spec), "split": spec["split"]} != record:
                raise RuntimeError(f"Calibration changed at {name}/{record['id']}")
            image = capture / record["image"]
            if not complete_png(image):
                temporary = image.with_name(f"{image.stem}.tmp.png")
                scene.render.filepath = str(temporary)
                if "FINISHED" not in bpy.ops.render.render(write_still=True) or not complete_png(temporary):
                    raise RuntimeError(f"Render failed for {image}")
                temporary.replace(image)
            hashes[image.relative_to(dataset).as_posix()] = digest(image)
        print(f"Rendered {name} ({len(hashes)}/{total})", flush=True)

    final_chair = chair_signature()
    if final_chair.keys() != original_chair.keys() or any(
        not np.array_equal(final_chair[name], vertices) for name, vertices in original_chair.items()
    ):
        raise RuntimeError("Chair geometry changed during capture")
    all_checks = [check for cameras in checks.values() for check in cameras.values()]
    report = {
        "complete": True,
        "image_count": len(hashes),
        "capture_plan_sha256": digest(plan_path),
        "max_blender_projection_error_px": max(row["projection_max_px"] for row in all_checks),
        "min_full_mesh_image_margin_px": min(row["minimum_border_px"] for row in all_checks),
        "min_body_height_px": min(row["body_height_px"] for row in all_checks),
        "chair_preserved": True,
        "geometry_checks": checks,
        "images_sha256": hashes,
        "seconds": perf_counter() - started,
    }
    write_json(dataset / "render_report.json", report)
    print(f"Completed {len(hashes)} renders in {report['seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", required=True, type=Path)
    parser.add_argument("--dataset", type=Path, default=Path(__file__).resolve().parent / "dataset")
    parser.add_argument("--engine", choices=["BLENDER_WORKBENCH", "BLENDER_EEVEE"],
                        default="BLENDER_WORKBENCH")
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    args = parser.parse_args(argv)
    run(args.project.resolve(), args.dataset.resolve(), args.engine)
