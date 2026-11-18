"""Capture paired Eevee renders with independent body and floor materials."""

import argparse
import json
from math import cos, radians, sin
from pathlib import Path
import re
import sys
from time import perf_counter

import bpy
import numpy as np


STUDY = Path(__file__).resolve().parent
ROOT = STUDY.parents[2]
PRIOR = STUDY.with_name("lower_body_lift_study")
sys.dont_write_bytecode = True
sys.path[:0] = [str(ROOT / "code/blender"), str(PRIOR)]
from export_scene import add_human, chair_signature, load_mesh
from render_lift_cases import check_full_mesh, digest
from render_views import apply_camera, check_projection, complete_png, configure, write_json


TRAIN_CAMERAS = {"train_near_left", "train_front", "train_near_right", "train_oblique_left",
                 "train_oblique_right", "train_low_right"}
VARIANTS = {"standard": (False, False), "body": (True, False), "floor": (False, True), "both": (True, True)}
SEED = 20261118
DEVELOPMENT_BODY = ((.22, .29, .36, .32), (.62, .43, .29, .74), (.17, .18, .20, .49),
                    (.38, .51, .42, .85), (.55, .32, .45, .57))
DEVELOPMENT_FLOOR = ((.38, .29, .17, .53), (.33, .44, .52, .72), (.58, .48, .31, .88),
                     (.19, .20, .22, .39), (.43, .49, .35, .64))
HOLDOUT_BODY = ((.28, .17, .16, .62), (.54, .61, .68, .46), (.21, .35, .30, .76),
                (.40, .24, .12, .66))
HOLDOUT_FLOOR = ((.25, .32, .40, .82), (.47, .36, .35, .61), (.30, .38, .26, .70),
                 (.51, .57, .61, .45))


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def holdout_specs():
    choices = (("material_holdout_left", -61, 12, 2.42, 33, -1.5),
               ("material_holdout_front", 9, 12, 2.44, 33, .75),
               ("material_holdout_right", 57, 7, 2.45, 33, 1.25))
    target = [.007, .168, .242]
    for key, azimuth, elevation, distance, focal, roll in choices:
        a, e = radians(azimuth), radians(elevation)
        offset = (distance * cos(e) * sin(a), distance * cos(e) * cos(a), distance * sin(e))
        yield {"id": key, "split": "holdout", "target": target,
               "location": [a + b for a, b in zip(target, offset, strict=True)],
               "azimuth_deg": azimuth, "elevation_deg": elevation, "distance_m": distance,
               "lens_mm": focal, "roll_deg": roll, "framing": "whole"}


def all_camera_specs():
    old = read_json(PRIOR / "dataset/capture_plan.json")["camera_records"]
    development = [r for r in old if r["id"] in TRAIN_CAMERAS and r["split"] == "train"]
    if len(development) != len(TRAIN_CAMERAS):
        raise ValueError("Unexpected cameras in the prior training calibration")
    return development, list(holdout_specs())


def palette_assignments(rows, test):
    families = sorted({r["family"] for r in rows})
    generator_body = np.random.default_rng(SEED + (32 if test else 0))
    generator_floor = np.random.default_rng(SEED + (57 if test else 11))
    body, floor = (HOLDOUT_BODY, HOLDOUT_FLOOR) if test else (DEVELOPMENT_BODY, DEVELOPMENT_FLOOR)

    def balanced_choices(palette, generator):
        pool = list(palette) * ((len(families) + len(palette) - 1) // len(palette))
        generator.shuffle(pool)
        return pool[:len(families)]

    return {family: {"body": list(b), "floor": list(f)} for family, b, f in
            zip(families, balanced_choices(body, generator_body), balanced_choices(floor, generator_floor), strict=True)}


def material_values(material):
    shader = next(node for node in material.node_tree.nodes if node.type == "BSDF_PRINCIPLED")
    rgba = shader.inputs["Base Color"].default_value
    return [*map(float, rgba[:3]), float(shader.inputs["Roughness"].default_value)]


def set_material(material, values):
    rgba = (*values[:3], 1.)
    shader = next(node for node in material.node_tree.nodes if node.type == "BSDF_PRINCIPLED")
    shader.inputs["Base Color"].default_value = rgba
    shader.inputs["Roughness"].default_value = values[3]
    material.diffuse_color = rgba


def light_signature(scene):
    return {light.name: {"location": list(light.location), "rotation": list(light.rotation_euler),
                         "energy": light.data.energy, "color": list(light.data.color), "type": light.data.type,
                         "size": light.data.size if light.data.type == "AREA" else None}
            for light in scene.objects if light.type == "LIGHT"}


def prepare_rows(reference, phase):
    rows = read_json(reference / "examples.json")["examples"]
    roles = {"train", "val"} if phase != "test" else {"test"}
    rows = sorted((r for r in rows if r["split"] in roles), key=lambda r: r["id"])
    if phase == "smoke":
        first_family = rows[0]["family"]
        rows = [row for row in rows if row["family"] == first_family]
    names = [row["id"] for row in rows]
    if not names or len(names) != len(set(names)) or any(not re.fullmatch(r"[A-Za-z0-9_-]+", n) for n in names):
        raise ValueError("Expected unique model case names")
    for family in {r["family"] for r in rows}:
        members = [r for r in rows if r["family"] == family]
        if {r["state"] for r in members} != {"ground", "left", "right"} or len(members) != 3:
            raise ValueError(f"Expected one matched triplet at {family}")
    return rows


def prepare_capture(reference, rows, phase):
    source = ROOT / "model/chair.blend"
    bpy.ops.wm.open_mainfile(filepath=str(source))
    scene = bpy.context.scene
    configure(scene, "BLENDER_EEVEE", 8)
    bpy.context.view_layer.update()
    before = chair_signature()
    lights = light_signature(scene)
    camera_data = bpy.data.cameras.new("Material contact lens")
    camera_data.type, camera_data.sensor_fit, camera_data.sensor_width = "PERSP", "HORIZONTAL", 36.
    camera_data.clip_start, camera_data.clip_end = .03, 100.
    camera = bpy.data.objects.new("Material contact camera", camera_data)
    scene.collection.objects.link(camera)
    scene.camera = camera

    prior_records, heldout = all_camera_specs()
    if phase == "smoke":
        prior_records = prior_records[:2]
    specs = heldout if phase == "test" else [r["capture"] for r in prior_records]
    records = [{**apply_camera(camera, spec), "split": spec["split"]} for spec in specs]
    if phase != "test" and records != prior_records:
        raise ValueError("Training calibration changed")

    actor, vertices, mesh_hashes, checks = None, {}, {}, {}
    for row in rows:
        name = row["id"]
        path = reference / "cases" / name / "reference/mesh.npz"
        mesh_hashes[name] = digest(path)
        expected = row.get("reference_sha256", {}).get("mesh.npz")
        if expected and mesh_hashes[name] != expected:
            raise ValueError(f"The reference mesh hash changed in {name}")
        mesh_vertices, faces = load_mesh(path)
        if actor is None:
            actor, topology = add_human(scene, mesh_vertices, faces), faces
        elif not np.array_equal(faces, topology):
            raise ValueError(f"SMPL-X topology changed in {name}")
        with np.load(path, allow_pickle=False) as archive:
            joints = np.asarray(archive["joints_m"], dtype=float)
        if joints.shape != (55, 3) or not np.isfinite(joints).all():
            raise ValueError(f"Invalid metric joints in {name}")
        vertices[name], checks[name] = mesh_vertices, {}
        points = np.vstack((joints, mesh_vertices[::50]))
        for spec, record in zip(specs, records, strict=True):
            apply_camera(camera, spec)
            checked = check_projection(scene, camera, record, points)
            if checked["joint_in_frame_count"] != len(joints):
                raise ValueError(f"Some joints leave the image at {name}/{record['id']}")
            checks[name][record["id"]] = {**checked, **check_full_mesh(record, mesh_vertices)}

    return scene, actor, camera, specs, records, vertices, mesh_hashes, checks, before, lights, digest(source)


def render_phase(reference, captures, phase, variants):
    rows = prepare_rows(reference, phase)
    palettes = palette_assignments(rows, phase == "test")
    scene, actor, camera, specs, records, vertices, mesh_hashes, checks, chair, lights, chair_hash = prepare_capture(
        reference, rows, phase)
    materials = {"body": actor.data.materials[0], "floor": scene.objects["Preview ground"].data.materials[0]}
    original = {key: material_values(mat) for key, mat in materials.items()}
    for variant in variants:
        output = captures / variant
        output.mkdir(parents=True, exist_ok=True)
        changes = dict(zip(materials, VARIANTS[variant], strict=True))
        plan = {"appearance": variant, "phase": phase, "blender_version": bpy.app.version_string,
                "render_engine": "BLENDER_EEVEE", "samples": 8, "chair_sha256": chair_hash,
                "examples_sha256": digest(reference / "examples.json"), "camera_records": records,
                "reference_mesh_sha256": mesh_hashes, "lights": lights, "recipe_sha256": digest(Path(__file__)),
                "material_components": ["r", "g", "b", "roughness"], "material_palette": {
                    family: {key: entries[key] if change else original[key] for key, change in changes.items()}
                    for family, entries in palettes.items()},
                "case_families": {row["id"]: row["family"] for row in rows}}
        plan_path = output / f"{phase}_plan.json"
        if plan_path.exists() and read_json(plan_path) != plan:
            raise ValueError(f"Established capture plan changed at {output}/{phase}")
        write_json(plan_path, plan)
        started, hashes = perf_counter(), {}
        for row in rows:
            name = row["id"]
            actor.data.vertices.foreach_set("co", vertices[name].ravel())
            actor.data.update()
            for key, material in materials.items():
                set_material(material, plan["material_palette"][row["family"]][key])
            view = output / "cases" / name / "views"
            (view / "images").mkdir(parents=True, exist_ok=True)
            write_json(view / "cameras.json", records)
            for spec, record in zip(specs, records, strict=True):
                if {**apply_camera(camera, spec), "split": spec["split"]} != record:
                    raise ValueError(f"Calibration changed for {name}/{record['id']}")
                image = view / record["image"]
                if not complete_png(image):
                    partial = image.with_suffix(".tmp.png")
                    scene.render.filepath = str(partial)
                    if "FINISHED" not in bpy.ops.render.render(write_still=True) or not complete_png(partial):
                        raise RuntimeError(f"Render failed: {image}")
                    partial.replace(image)
                hashes[image.relative_to(output).as_posix()] = digest(image)
            print(f"{phase} / {variant} / {name}: {len(hashes)}/{len(rows) * len(records)}", flush=True)

        chair_after = chair_signature()
        if chair_after.keys() != chair.keys() or any(not np.array_equal(chair_after[k], before) for k, before in chair.items()):
            raise ValueError("The render changed the chair geometry")
        if light_signature(scene) != lights:
            raise ValueError("The render changed the lights")
        flat_checks = [item for group in checks.values() for item in group.values()]
        report = {"complete": True, "image_count": len(hashes), "capture_plan_sha256": digest(plan_path),
                  "chair_preserved": True, "lights_preserved": True, "geometry_checks": checks,
                  "images_sha256": hashes, "max_blender_projection_error_px": max(c["projection_max_px"] for c in flat_checks),
                  "min_full_mesh_image_margin_px": min(c["minimum_border_px"] for c in flat_checks),
                  "min_body_height_px": min(c["body_height_px"] for c in flat_checks), "seconds": perf_counter() - started}
        write_json(output / f"{phase}_report.json", report)
        print(f"Completed {phase} {variant}: {len(hashes)} in {report['seconds']:.1f}s", flush=True)


def combine(captures, variants):
    for variant in variants:
        location = captures / variant
        paths = [location / f"{phase}_report.json" for phase in ("development", "test")]
        if not all(p.exists() for p in paths):
            continue
        development, test = map(read_json, paths)
        keys = set(development["images_sha256"])
        if keys.intersection(test["images_sha256"]):
            raise ValueError(f"Development and test paths overlap in {variant}")
        images = {**development["images_sha256"], **test["images_sha256"]}
        write_json(location / "render_report.json", {"complete": True, "image_count": len(images),
                   "images_sha256": images, "development_report_sha256": digest(paths[0]),
                   "test_report_sha256": digest(paths[1])})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("smoke", "development", "test", "all"))
    parser.add_argument("--variant", choices=VARIANTS, action="append")
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:])
    variants = args.variant or list(VARIANTS)
    phases = ("development", "test") if args.phase == "all" else (args.phase,)
    reference = PRIOR / "dataset" if args.phase == "smoke" else STUDY / "references"
    captures = STUDY / "runtime/smoke" if args.phase == "smoke" else STUDY / "captures"
    for phase in phases:
        render_phase(reference, captures, phase, variants)
    if args.phase != "smoke":
        combine(captures, variants)


if __name__ == "__main__":
    main()
