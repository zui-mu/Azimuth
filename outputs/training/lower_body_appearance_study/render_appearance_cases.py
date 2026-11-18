"""Render calibrated appearance pairs in a project-local experiment directory."""

import argparse
import json
from math import cos, radians, sin
from pathlib import Path
import re
import sys
from time import perf_counter

import bpy
from mathutils import Vector
import numpy as np


ROOT = Path(__file__).resolve().parents[3]
STUDY = Path(__file__).resolve().parent
SOURCE = ROOT / "outputs/training/lower_body_lift_study"
sys.dont_write_bytecode = True
sys.path[:0] = [str(ROOT / "code/blender"), str(SOURCE)]
from export_scene import add_human, chair_signature, load_mesh
from render_lift_cases import check_full_mesh, digest
from render_views import apply_camera, check_projection, complete_png, configure, write_json


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def fresh_specs():
    target = [.015, .175, .235]
    settings = (
        ("fresh_left", -66, 12, 2.43, 34, -2.),
        ("fresh_front", -8, 20, 2.37, 31, 1.5),
        ("fresh_right", 64, 4, 2.41, 32, 2.),
    )
    for name, azimuth, elevation, distance, lens, roll in settings:
        yaw, pitch = radians(azimuth), radians(elevation)
        offset = [distance * cos(pitch) * sin(yaw), distance * cos(pitch) * cos(yaw), distance * sin(pitch)]
        yield {"id": name, "split": "holdout", "target": target,
               "location": [a + b for a, b in zip(target, offset, strict=True)],
               "azimuth_deg": azimuth, "elevation_deg": elevation, "distance_m": distance,
               "lens_mm": lens, "roll_deg": roll, "framing": "whole"}


def appearance_material(material, rgba, roughness):
    material.diffuse_color = rgba
    shader = next(node for node in material.node_tree.nodes if node.type == "BSDF_PRINCIPLED")
    shader.inputs["Base Color"].default_value = rgba
    shader.inputs["Roughness"].default_value = roughness


def configure_novel_eevee(scene, actor):
    # Keep geometry fixed while shifting light direction, softness, and material contrast.
    lights = (
        ("Key", (-2.0, 2.8, 3.0), 860., 2.3, (1., .83, .67)),
        ("Fill", (2.4, 1.1, 1.6), 280., 2.8, (.67, .79, 1.)),
        ("Rim", (1.2, -2.5, 2.1), 470., 2.0, (.92, .97, 1.)),
    )
    target = Vector((0., .16, .33))
    for name, position, power, size, color in lights:
        light = scene.objects[name]
        light.location = position
        light.rotation_euler = (target - light.location).to_track_quat("-Z", "Y").to_euler()
        light.data.energy, light.data.size, light.data.color = power, size, color
    appearance_material(actor.data.materials[0], (.30, .37, .43, 1.), .78)
    floor = scene.objects["Preview ground"]
    appearance_material(floor.data.materials[0], (.34, .27, .20, 1.), .88)


def render(reference, output, specs, expected_records, engine, preset, selected_splits):
    examples_path = reference / "examples.json"
    rows = [r for r in read_json(examples_path)["examples"] if r["split"] in selected_splits]
    names = [row["id"] for row in rows]
    if not names or len(names) != len(set(names)) or any(not re.fullmatch(r"[a-zA-Z0-9_-]+", n) for n in names):
        raise ValueError("Expected unique reference case names")

    source = ROOT / "model/chair.blend"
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
    chair_before = chair_signature()
    data = bpy.data.cameras.new("Paired appearance lens")
    data.type, data.sensor_fit, data.sensor_width = "PERSP", "HORIZONTAL", 36.
    data.clip_start, data.clip_end = .03, 100.
    camera = bpy.data.objects.new("Paired appearance camera", data)
    scene.collection.objects.link(camera)
    scene.camera = camera
    records = [{**apply_camera(camera, spec), "split": spec["split"]} for spec in specs]
    if expected_records is not None and records != expected_records:
        raise ValueError("The rerender changed a paired reference camera")

    actor, vertices_by_pose, mesh_hashes, checks = None, {}, {}, {}
    for row in rows:
        name = row["id"]
        mesh = reference / "cases" / name / "reference/mesh.npz"
        mesh_hashes[name] = digest(mesh)
        expected_mesh_hash = row.get("reference_sha256", {}).get("mesh.npz")
        if expected_mesh_hash and mesh_hashes[name] != expected_mesh_hash:
            raise ValueError(f"Reference mesh hash changed for {name}")
        if reference == SOURCE / "dataset":
            origin = reference / "cases" / name / "views/cameras.json"
            if [r for r in read_json(origin) if r.get("split") == "train"] != expected_records:
                raise ValueError(f"Source camera records are not shared for {name}")
        vertices, faces = load_mesh(mesh)
        if actor is None:
            actor, topology = add_human(scene, vertices, faces), faces
        elif not np.array_equal(faces, topology):
            raise ValueError(f"The vertex topology changed for {name}")
        with np.load(mesh, allow_pickle=False) as archive:
            joints = np.asarray(archive["joints_m"], dtype=float)
        if joints.shape != (55, 3) or not np.isfinite(joints).all():
            raise ValueError(f"Invalid metric reference joints in {mesh}")
        vertices_by_pose[name], checks[name] = vertices, {}
        points = np.vstack((joints, vertices[::50]))
        for spec, record in zip(specs, records, strict=True):
            apply_camera(camera, spec)
            checked = check_projection(scene, camera, record, points)
            if checked["joint_in_frame_count"] != len(joints):
                raise ValueError(f"Some joints leave the image at {name}/{record['id']}")
            checks[name][record["id"]] = {**checked, **check_full_mesh(record, vertices)}

    if preset == "warm_directional_eevee":
        configure_novel_eevee(scene, actor)
    output.mkdir(parents=True, exist_ok=True)
    plan_path = output / "capture_plan.json"
    plan = {"camera_records": records, "appearance": preset, "render_engine": engine,
            "samples": 8, "blender_version": bpy.app.version_string,
            "chair_sha256": digest(source), "examples_sha256": digest(examples_path),
            "reference_mesh_sha256": mesh_hashes, "recipe_sha256": digest(Path(__file__))}
    if plan_path.exists() and read_json(plan_path) != plan:
        raise ValueError(f"Established capture plan changed at {output}")
    write_json(plan_path, plan)

    started, hashes = perf_counter(), {}
    for name, vertices in vertices_by_pose.items():
        actor.data.vertices.foreach_set("co", vertices.ravel())
        actor.data.update()
        capture = output / "cases" / name / "views"
        (capture / "images").mkdir(parents=True, exist_ok=True)
        write_json(capture / "cameras.json", records)
        for spec, record in zip(specs, records, strict=True):
            if {**apply_camera(camera, spec), "split": spec["split"]} != record:
                raise RuntimeError(f"Calibration changed for {name}/{record['id']}")
            image = capture / record["image"]
            if not complete_png(image):
                temporary = image.with_name(f"{image.stem}.tmp.png")
                scene.render.filepath = str(temporary)
                if "FINISHED" not in bpy.ops.render.render(write_still=True) or not complete_png(temporary):
                    raise RuntimeError(f"Render failed at {image}")
                temporary.replace(image)
            hashes[image.relative_to(output).as_posix()] = digest(image)
        print(f"Rendered {preset} {name} ({len(hashes)}/{len(names) * len(records)})", flush=True)

    chair_after = chair_signature()
    if chair_after.keys() != chair_before.keys() or any(
        not np.array_equal(chair_after[name], vertices) for name, vertices in chair_before.items()
    ):
        raise RuntimeError("Chair geometry changed during rendering")
    coverage = [check for views in checks.values() for check in views.values()]
    report = {"complete": True, "image_count": len(hashes), "capture_plan_sha256": digest(plan_path),
              "chair_preserved": True, "geometry_checks": checks, "images_sha256": hashes,
              "max_blender_projection_error_px": max(check["projection_max_px"] for check in coverage),
              "min_full_mesh_image_margin_px": min(check["minimum_border_px"] for check in coverage),
              "min_body_height_px": min(check["body_height_px"] for check in coverage),
              "seconds": perf_counter() - started}
    write_json(output / "render_report.json", report)
    print(f"Completed {preset}: {len(hashes)} images in {report['seconds']:.1f}s", flush=True)
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("paired", "fresh"))
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:])
    captures = STUDY / "captures"
    if args.mode == "paired":
        reference = SOURCE / "dataset"
        expected = [r for r in read_json(reference / "capture_plan.json")["camera_records"] if r["split"] == "train"]
        render(reference, captures / "eevee", [r["capture"] for r in expected], expected,
               "BLENDER_EEVEE", "original_chair_eevee", {"train", "val"})
    else:
        reference = STUDY / "new_reference"
        specs = list(fresh_specs())
        expected = render(reference, captures / "fresh_workbench", specs, None,
                          "BLENDER_WORKBENCH", "original_chair_workbench", {"test"})
        render(reference, captures / "fresh_eevee", specs, expected,
               "BLENDER_EEVEE", "warm_directional_eevee", {"test"})


if __name__ == "__main__":
    main()
