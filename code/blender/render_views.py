"""Render shared, calibrated camera coverage for existing Azimuth pilot poses."""

import argparse
from hashlib import sha256
import json
from math import cos, radians, sin
from pathlib import Path
import shutil
import sys
from time import perf_counter

import bpy
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Matrix, Vector
import numpy as np


WIDTH, HEIGHT = 256, 192


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def camera_specs(seed):
    rng = np.random.default_rng(seed)
    specs = []
    for sector in range(12):
        for elevation in (-6, 8, 28, 54):
            for distance in (1.8, 2.8, 4.0):
                for _ in range(2):
                    azimuth = 30 * sector + rng.uniform(-12, 12)
                    pitch = elevation + rng.uniform(-3, 3)
                    radius = distance + rng.uniform(-0.12, 0.12)
                    a, e = radians(azimuth), radians(pitch)
                    location = [radius * cos(e) * sin(a),
                                .14 + radius * cos(e) * cos(a),
                                max(-.32, .28 + radius * sin(e))]
                    framing = str(rng.choice(["whole", "upper", "lower"], p=[.7, .15, .15]))
                    target_z = {"whole": .27, "upper": .72, "lower": -.18}[framing]
                    target = [rng.uniform(-.10, .10), .14 + rng.uniform(-.08, .08),
                              target_z + rng.uniform(-.06, .06)]
                    lens = rng.uniform(25, 34)
                    if framing != "whole":
                        lens *= 1.5
                    specs.append({"id": f"view_{len(specs):03d}", "sector": sector,
                                  "azimuth_deg": float(azimuth), "elevation_deg": float(pitch),
                                  "distance_m": float(radius), "location": location,
                                  "target": target, "lens_mm": float(lens), "framing": framing,
                                  "roll_deg": float(rng.uniform(-4, 4))})
    split = {name: [] for name in ("train", "validation", "test")}
    for sector in range(12):
        ids = [row["id"] for row in specs if row["sector"] == sector]
        rng.shuffle(ids)
        split["validation"].extend(ids[:3])
        split["test"].extend(ids[3:6])
        split["train"].extend(ids[6:])
    return specs, split


def additional_specs(seed, count):
    """Stratify additional training cameras across azimuth, height and distance."""
    if count <= 0 or count % 432:
        raise ValueError("Additional camera count must be a positive multiple of 432")
    rng = np.random.default_rng(seed)
    specs = []
    for sector in range(24):
        for elevation in (-8, 0, 12, 26, 46, 68):
            for distance in (1.6, 2.6, 4.2):
                for _ in range(count // 432):
                    azimuth = 15 * sector + rng.uniform(-7, 7)
                    pitch = elevation + rng.uniform(-4, 4)
                    radius = distance + rng.uniform(-.12, .12)
                    a, e = radians(azimuth), radians(pitch)
                    location = [radius * cos(e) * sin(a),
                                .14 + radius * cos(e) * cos(a),
                                max(-.32, .28 + radius * sin(e))]
                    framing = str(rng.choice(["whole", "upper", "lower"], p=[.70, .15, .15]))
                    target_z = {"whole": .27, "upper": .70, "lower": -.16}[framing]
                    target = [rng.uniform(-.14, .14), .14 + rng.uniform(-.10, .10),
                              target_z + rng.uniform(-.08, .08)]
                    lens = rng.uniform(22, 44)
                    if framing != "whole":
                        lens *= 1.3
                    specs.append({"id": f"extra_{len(specs):04d}", "sector": sector,
                                  "azimuth_deg": float(azimuth), "elevation_deg": float(pitch),
                                  "distance_m": float(radius), "location": location,
                                  "target": target, "lens_mm": float(lens), "framing": framing,
                                  "roll_deg": float(rng.uniform(-9, 9))})
    return specs


def read_base(directory, args, pose_splits):
    manifest_path = directory / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    records = json.loads((directory / "cameras.json").read_text())
    if not manifest.get("complete") or manifest.get("preview"):
        raise ValueError("Base capture must be complete")
    if manifest["pose_splits"] != pose_splits:
        raise ValueError("Base capture uses a different pose split")
    if any(manifest[key] != expected for key, expected in
           (("engine", args.engine), ("samples", args.samples), ("width", WIDTH), ("height", HEIGHT))):
        raise ValueError("Base capture render settings differ")
    if sha256(json.dumps(records, sort_keys=True).encode()).hexdigest() != manifest["cameras_sha256"]:
        raise ValueError("Base camera fingerprint mismatch")
    provenance = {"directory": str(directory), "manifest_sha256": sha256(manifest_path.read_bytes()).hexdigest(),
                  "camera_count": len(records), "additional_training_cameras": args.extra_views}
    return manifest, records, provenance


def complete_png(path):
    """Reject partial render files before resuming an interrupted capture."""
    if not path.is_file() or path.stat().st_size < 100:
        return False
    with path.open("rb") as handle:
        header = handle.read(24)
        handle.seek(-12, 2)
        ending = handle.read(12)
    return (header[:8] == b"\x89PNG\r\n\x1a\n"
            and int.from_bytes(header[16:20], "big") == WIDTH
            and int.from_bytes(header[20:24], "big") == HEIGHT
            and ending == b"\x00\x00\x00\x00IEND\xaeB`\x82")


def apply_camera(camera, spec):
    camera.location = spec["location"]
    rotation = (Vector(spec["target"]) - camera.location).to_track_quat("-Z", "Y").to_matrix()
    camera.rotation_euler = (rotation @ Matrix.Rotation(radians(spec["roll_deg"]), 3, "Z")).to_euler()
    camera.data.lens = spec["lens_mm"]
    bpy.context.view_layer.update()
    cv = Matrix.Diagonal((1, -1, -1, 1)) @ camera.matrix_world.inverted()
    focal = camera.data.lens * WIDTH / camera.data.sensor_width
    return {"id": spec["id"], "image": f"images/{spec['id']}.png",
            "width": WIDTH, "height": HEIGHT,
            "K": [[focal, 0., WIDTH / 2], [0., focal, HEIGHT / 2], [0., 0., 1.]],
            "R": [list(row) for row in cv.to_3x3()], "t": list(cv.to_translation()),
            "distortion": [0.] * 5, "capture": spec}


def check_projection(scene, camera, record, points):
    cv = points @ np.asarray(record["R"]).T + record["t"]
    projected = cv @ np.asarray(record["K"]).T
    pixels = projected[:, :2] / projected[:, 2:]
    blender = np.array([world_to_camera_view(scene, camera, Vector(p)) for p in points])
    expected = np.column_stack([blender[:, 0] * WIDTH, (1 - blender[:, 1]) * HEIGHT])
    error = float(np.linalg.norm(pixels - expected, axis=1).max())
    if error > .01 or np.min(cv[:, 2]) <= camera.data.clip_start:
        raise ValueError(f"Invalid calibration {record['id']}: {error} px")
    in_frame = ((pixels >= 0) & (pixels < [WIDTH, HEIGHT])).all(axis=1)
    return {"projection_max_px": error, "joint_in_frame_count": int(in_frame[:55].sum()),
            "joint_count": 55, "sampled_surface_in_frame_fraction": float(in_frame[55:].mean())}


def configure(scene, engine, samples):
    if scene.unit_settings.scale_length != 1.0:
        raise ValueError("Scene must use metres")
    scene.render.engine = engine
    scene.render.resolution_x, scene.render.resolution_y = WIDTH, HEIGHT
    scene.render.resolution_percentage = 100
    scene.render.pixel_aspect_x = scene.render.pixel_aspect_y = 1.
    scene.render.use_border = False
    scene.render.use_persistent_data = True
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.image_settings.color_depth = "8"
    if engine == "CYCLES":
        preferences = bpy.context.preferences.addons["cycles"].preferences
        preferences.compute_device_type = "CUDA"
        preferences.get_devices()
        for device in preferences.devices:
            device.use = device.type == "CUDA"
        scene.cycles.device = "GPU"
        scene.cycles.samples = samples
        scene.cycles.use_denoising = True
    elif hasattr(scene, "eevee") and hasattr(scene.eevee, "taa_render_samples"):
        scene.eevee.taa_render_samples = samples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261114)
    parser.add_argument("--engine", choices=["BLENDER_EEVEE", "CYCLES"], default="BLENDER_EEVEE")
    parser.add_argument("--samples", type=int, default=16)
    parser.add_argument("--preview", action="store_true")
    parser.add_argument("--base-dataset", type=Path, help="Reuse completed views and their validation/test splits")
    parser.add_argument("--extra-views", type=int, default=0, help="Additional shared training cameras, multiple of 432")
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:])
    if bool(args.base_dataset) != bool(args.extra_views):
        parser.error("Use --base-dataset together with a positive --extra-views")
    project, output = args.project.resolve(), args.output.resolve()
    if args.base_dataset and args.base_dataset.resolve() == output:
        parser.error("Expanded output must differ from the base dataset")
    output.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(project / "code" / "blender"))
    from export_scene import add_human, load_mesh
    scene = bpy.context.scene
    configure(scene, args.engine, args.samples)
    scene.objects["SMPL-X neutral | seated"].hide_render = True
    specs, camera_splits = camera_specs(args.seed)
    pose_splits = json.loads((project / "data/training/pilot/manifest.json").read_text())["split"]
    base = None
    base_records = {}
    if args.base_dataset:
        args.base_dataset = args.base_dataset.resolve()
        base, inherited, provenance = read_base(args.base_dataset, args, pose_splits)
        base_records = {row["id"]: row for row in inherited}
        extra = additional_specs(args.seed, args.extra_views)
        if set(base_records) & {row["id"] for row in extra}:
            raise ValueError("Additional camera IDs overlap the base dataset")
        specs = [row["capture"] for row in inherited] + extra
        camera_splits = {name: list(ids) for name, ids in base["camera_splits"].items()}
        camera_splits["train"].extend(row["id"] for row in extra)
    pose_ids = ["pilot_006"] + [f"pilot_{i:03d}" for i in range(1, 13) if i != 6]
    geometry = project / "data/training/pilot_geometry"
    if args.preview:
        candidates = specs[len(base_records):] if base_records else specs
        specs = [candidates[i] for i in np.linspace(0, len(candidates) - 1, 12).astype(int)]
        pose_ids = ["pilot_006"]
    collection = bpy.data.collections.new("Expanded capture")
    scene.collection.children.link(collection)
    camera_data = bpy.data.cameras.new("Expanded camera")
    camera_data.type = "PERSP"
    camera_data.sensor_fit = "HORIZONTAL"
    camera_data.sensor_width = 36.
    camera_data.clip_start, camera_data.clip_end = .03, 100.
    camera = bpy.data.objects.new("Expanded camera", camera_data)
    collection.objects.link(camera)
    scene.camera = camera
    records = [apply_camera(camera, row) for row in specs]
    config = {"format_version": 1, "seed": args.seed, "engine": args.engine,
              "samples": args.samples, "width": WIDTH, "height": HEIGHT,
              "camera_splits": camera_splits, "pose_splits": pose_splits,
              "source_blend_sha256": sha256((project / "model/seated.blend").read_bytes()).hexdigest(),
              "sources": {name: {suffix: sha256((geometry / f"{name}{suffix}.npz").read_bytes()).hexdigest()
                                 for suffix in ("", "_pose")} for name in pose_ids},
              "cameras_sha256": sha256(json.dumps(records, sort_keys=True).encode()).hexdigest(),
              "preview": args.preview, "poses": pose_ids, "views_per_pose": len(specs),
              "expected_images": len(pose_ids) * len(specs)}
    if base:
        if config["source_blend_sha256"] != base["source_blend_sha256"]:
            raise ValueError("Source Blender scene changed since base capture")
        if any(base["sources"][name] != source for name, source in config["sources"].items()):
            raise ValueError("Source pose or geometry changed since base capture")
        for record in records:
            if record["id"] in base_records and record != base_records[record["id"]]:
                raise ValueError("Inherited camera calibration changed")
        config["base_dataset"] = provenance
    manifest_path = output / "manifest.json"
    if manifest_path.exists():
        previous = json.loads(manifest_path.read_text())
        if any(previous.get(key) != value for key, value in config.items()):
            raise ValueError("Output belongs to another configuration. Choose a new directory.")
    write_json(manifest_path, {**config, "complete": False})
    write_json(output / "cameras.json", records)
    started = perf_counter()
    actor = None
    completed = 0
    for pose_id in pose_ids:
        vertices, faces = load_mesh(geometry / f"{pose_id}.npz")
        if actor is None:
            actor = add_human(scene, vertices, faces)
        else:
            actor.data.vertices.foreach_set("co", vertices.ravel())
            actor.data.update()
        with np.load(geometry / f"{pose_id}.npz", allow_pickle=False) as archive:
            points = np.vstack([archive["joints_m"], vertices[::50]])
        destination = output / "views" / pose_id
        destination.mkdir(parents=True, exist_ok=True)
        checks = {}
        for spec, record in zip(specs, records):
            current = apply_camera(camera, spec)
            if current != record:
                raise ValueError("Camera differs between poses")
            checks[spec["id"]] = check_projection(scene, camera, record, points)
            path = destination / f"{spec['id']}.png"
            if not complete_png(path) and spec["id"] in base_records:
                original = args.base_dataset / "views" / pose_id / path.name
                if not complete_png(original):
                    raise ValueError(f"Base image is incomplete: {original}")
                shutil.copy2(original, path)
            if not complete_png(path):
                scene.render.filepath = str(path)
                result = bpy.ops.render.render(write_still=True)
                if "FINISHED" not in result or not path.is_file():
                    raise RuntimeError(f"Render failed {path}")
            completed += 1
            if completed % 12 == 0:
                progress = {"images": completed, "total": config["expected_images"],
                            "pose": pose_id, "seconds": perf_counter() - started}
                write_json(output / "progress.json", progress)
                print("PROGRESS " + json.dumps(progress), flush=True)
        write_json(destination / "checks.json", checks)
    maximum = max(check["projection_max_px"] for name in pose_ids
                  for check in json.loads((output / "views" / name / "checks.json").read_text()).values())
    write_json(manifest_path, {**config, "complete": True, "projection_max_px": maximum,
                               "seconds": perf_counter() - started})
    print("RESULT " + json.dumps({"images": completed, "projection_max_px": maximum,
                                  "seconds": perf_counter() - started}), flush=True)


if __name__ == "__main__":
    main()
