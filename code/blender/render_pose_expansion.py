"""Capture approved seated poses with the immutable multiview_v2 camera table."""

import argparse
from contextlib import contextmanager
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path
import re
import shutil
import sys
from time import perf_counter, sleep


SPLIT_NAMES = ("train", "validation", "test")
PREVIEW_SIZE = 512
REVIEW_DIRECTIONS = {"front": (0., 4., .35), "side": (4., 0., .35),
                     "three_quarter": (2.6, 4., 1.4)}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def json_digest(value):
    return sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def publish(temporary, destination):
    # On Windows a progress reader can briefly hold the destination open.
    for attempt in range(12):
        try:
            temporary.replace(destination)
            return
        except PermissionError:
            if attempt == 11:
                raise
            sleep(.05 * (attempt + 1))


def temporary_path(path):
    return path.with_name(f"{path.stem}.tmp{path.suffix}")


def write_json(path, value):
    temporary = temporary_path(path)
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    publish(temporary, path)


@contextmanager
def capture_lock(directory):
    # The OS releases the lock even if Blender crashes during a render.
    with (directory / ".capture.lock").open("a+b") as handle:
        if os.name == "nt":
            import msvcrt

            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def require_matching_config(path, config):
    if path.exists():
        previous = read_json(path)
        for key, value in config.items():
            if previous.get(key) != value:
                raise ValueError(f"Existing output configuration differs at {key}: {path}")
        return previous
    return {}


def copy_base_image(source, destination, complete_png):
    if not complete_png(source):
        raise ValueError(f"Base capture image is incomplete: {source}")
    if complete_png(destination):
        if source.read_bytes() != destination.read_bytes():
            raise ValueError(f"Existing inherited image differs from its source: {destination}")
        return
    temporary = temporary_path(destination)
    shutil.copy2(source, temporary)
    publish(temporary, destination)


def valid_preview_png(path):
    if not path.is_file() or path.stat().st_size < 100:
        return False
    with path.open("rb") as handle:
        header = handle.read(24)
        handle.seek(-12, 2)
        ending = handle.read()
    return (header[:8] == b"\x89PNG\r\n\x1a\n"
            and int.from_bytes(header[16:20], "big") == PREVIEW_SIZE
            and int.from_bytes(header[20:24], "big") == PREVIEW_SIZE
            and ending == b"\x00\x00\x00\x00IEND\xaeB\x60\x82")


def render_image(scene, path, valid_png):
    import bpy

    temporary = temporary_path(path)
    scene.render.filepath = str(temporary)
    if "FINISHED" not in bpy.ops.render.render(write_still=True) or not valid_png(temporary):
        raise RuntimeError(f"Blender did not finish render: {path}")
    publish(temporary, path)


def validate_partition(splits, ids, counts):
    if set(splits) != set(SPLIT_NAMES):
        raise ValueError("Invalid split names")
    members = [item for name in SPLIT_NAMES for item in splits[name]]
    if (tuple(len(splits[name]) for name in SPLIT_NAMES) != counts
            or len(members) != len(ids) or set(members) != ids):
        raise ValueError("Invalid split counts, overlap, or unknown IDs")


def read_geometry(directory, project=None):
    manifest = read_json(directory / "manifest.json")
    if manifest.get("format_version") != 1 or (project and manifest.get("complete") is not True):
        raise ValueError("Expected format-1 geometry and a completed manifest for full capture")
    rows = {row["pose_id"]: row for row in manifest["poses"]}
    expected_ids = {f"seated_{i:03d}" for i in range(1, 25)}
    if set(rows) != expected_ids or len(manifest["poses"]) != len(expected_ids):
        raise ValueError("Expected all 24 unique seated pose IDs")
    validate_partition(manifest["pose_splits"], expected_ids, (16, 4, 4))
    for name, row in rows.items():
        if (row["group_id"] != name or row["geometry"] != f"{name}.npz"
                or row["pose"] != f"{name}_pose.npz"):
            raise ValueError(f"Invalid geometry catalog paths or provenance for {name}")
        for key in ("geometry", "pose"):
            resolved = (directory / row[key]).resolve()
            if resolved.parent != directory or (project and not resolved.is_relative_to(project)):
                raise ValueError(f"Source file leaves its geometry directory: {resolved}")
    return manifest, rows


def verify_loaded_scene(project):
    import bpy

    expected = digest(project / "model" / "seated.blend")
    if not bpy.data.filepath or digest(Path(bpy.data.filepath)) != expected:
        raise ValueError("Open the project's seated.blend or a byte-identical copy")
    return expected


def load_actor(scene, filename, actor=None, topology=None):
    import numpy as np
    from export_scene import add_human, load_mesh

    vertices, faces = load_mesh(filename)
    if actor is None:
        actor = add_human(scene, vertices, faces)
    else:
        if len(actor.data.vertices) != len(vertices) or not np.array_equal(topology, faces):
            raise ValueError(f"SMPL-X topology differs: {filename}")
        actor.data.vertices.foreach_set("co", vertices.ravel())
        actor.data.update()
    return actor, vertices, faces


def prepare_scene(engine, samples):
    import bpy
    from render_views import configure

    scene = bpy.context.scene
    configure(scene, engine, samples)
    source_actor = scene.objects["SMPL-X neutral | seated"]
    source_actor.hide_render = True
    source_actor.hide_set(True)
    collection = bpy.data.collections.new("Expansion capture")
    scene.collection.children.link(collection)
    camera_data = bpy.data.cameras.new("Expansion camera")
    camera_data.type = "PERSP"
    camera_data.sensor_fit = "HORIZONTAL"
    camera_data.sensor_width = 36.
    camera_data.clip_start, camera_data.clip_end = .03, 100.
    camera = bpy.data.objects.new("Expansion camera", camera_data)
    collection.objects.link(camera)
    scene.camera = camera
    return scene, camera


def capture_config(project, base, geometry, expanded, rows, scene_sha):
    from azimuth.training.view_manifest import validate_pose_catalog
    from render_views import WIDTH, HEIGHT

    source = read_json(base / "manifest.json")
    records = read_json(base / "cameras.json")
    if (source.get("format_version") != 1 or source.get("complete") is not True
            or source.get("preview") is not False):
        raise ValueError("Base dataset must be a completed format-1 capture")
    if ((source["width"], source["height"], source["engine"], source["samples"])
            != (WIDTH, HEIGHT, "BLENDER_EEVEE", 16)):
        raise ValueError("Base render settings differ from the planned capture")
    camera_ids = {record["id"] for record in records}
    if (len(records) != 1152 or len(camera_ids) != 1152
            or any(not re.fullmatch(r"(?:view|extra)_[0-9]+", name) for name in camera_ids)
            or json_digest(records) != source["cameras_sha256"]):
        raise ValueError("Base camera table differs from its fingerprint or has invalid IDs/count")
    validate_partition(source["camera_splits"], camera_ids, (1080, 36, 36))
    old_ids = {f"pilot_{i:03d}" for i in range(1, 13)}
    if set(source["poses"]) != old_ids or len(source["poses"]) != len(old_ids):
        raise ValueError("Base dataset must contain all 12 original poses")
    validate_partition(source["pose_splits"], old_ids, (8, 2, 2))
    original_split = read_json(project / "data" / "training" / "pilot" / "manifest.json")["split"]
    if source["pose_splits"] != original_split or scene_sha != source["source_blend_sha256"]:
        raise ValueError("Original pose split or seated Blender source changed since base capture")
    pilot_geometry = project / "data" / "training" / "pilot_geometry"
    pose_files = {}
    sources = {}
    for name in source["poses"] + sorted(rows):
        if name in old_ids:
            folder, label, mesh, origin = pilot_geometry, f"{name}_pose.npz", f"{name}.npz", "pilot"
        else:
            folder, label, mesh, origin = geometry, rows[name]["pose"], rows[name]["geometry"], "expanded"
        label_path, mesh_path = folder / label, folder / mesh
        pose_files[name] = {"label": label_path.relative_to(project).as_posix(),
                            "geometry": mesh_path.relative_to(project).as_posix(),
                            "origin": origin, "group_id": name}
        sources[name] = {"": digest(mesh_path), "_pose": digest(label_path)}
        if origin == "pilot":
            approved_hashes = source["sources"][name]
        else:
            approved_hashes = {"": rows[name]["sha256"]["geometry"], "_pose": rows[name]["sha256"]["pose"]}
        if sources[name] != approved_hashes:
            raise ValueError(f"Label or geometry changed since its source manifest was approved: {name}")
    config = {key: source[key] for key in
              ("seed", "width", "height", "engine", "samples", "camera_splits", "cameras_sha256")}
    config.update({"format_version": 2, "preview": False, "poses": list(pose_files),
                   "pose_splits": {name: source["pose_splits"][name] + expanded["pose_splits"][name]
                                   for name in SPLIT_NAMES},
                   "pose_files": pose_files, "sources": sources, "source_blend_sha256": scene_sha,
                   "geometry_manifest_sha256": digest(geometry / "manifest.json"),
                   "base_dataset": {"directory": base.relative_to(project).as_posix(),
                                    "manifest_sha256": digest(base / "manifest.json"),
                                    "camera_count": len(records)},
                   "views_per_pose": len(records), "expected_images": len(pose_files) * len(records)})
    validate_pose_catalog(project, config)
    return config, records


def capture(args, expanded, rows, scene_sha):
    import numpy as np
    from render_views import apply_camera, check_projection, complete_png

    config, records = capture_config(args.project, args.base_dataset, args.geometry, expanded, rows, scene_sha)
    started = perf_counter()
    output = args.output
    manifest_path = output / "manifest.json"
    require_matching_config(manifest_path, config)
    camera_path = output / "cameras.json"
    if camera_path.exists() and read_json(camera_path) != records:
        raise ValueError("Existing output has a different camera table")
    scene, camera = prepare_scene(config["engine"], config["samples"])
    for record in records:
        if apply_camera(camera, record["capture"]) != record:
            raise ValueError(f"Blender camera does not match inherited calibration: {record['id']}")
    if not camera_path.exists():
        temporary = temporary_path(camera_path)
        shutil.copyfile(args.base_dataset / "cameras.json", temporary)
        publish(temporary, camera_path)
    write_json(manifest_path, {**config, "complete": False})

    actor = topology = None
    completed = rendered = 0
    maximum = 0.
    record_ids = {record["id"] for record in records}

    def progress(pose_id):
        status = {"images": completed, "total": config["expected_images"], "pose": pose_id,
                  "rendered_this_run": rendered, "seconds": perf_counter() - started}
        write_json(output / "progress.json", status)
        print("PROGRESS " + json.dumps(status), flush=True)

    for pose_id, row in config["pose_files"].items():
        filename = args.project / row["geometry"]
        directory = output / "views" / pose_id
        directory.mkdir(parents=True, exist_ok=True)
        checks_path = directory / "checks.json"
        checks = read_json(checks_path) if checks_path.exists() else {}
        if not checks.keys() <= record_ids:
            raise ValueError(f"Camera check IDs do not match the capture: {checks_path}")
        is_base = row["origin"] == "pilot"
        if checks.keys() != record_ids:
            actor, vertices, topology = load_actor(scene, filename, actor, topology)
            with np.load(filename, allow_pickle=False) as archive:
                joints = archive["joints_m"]
                if joints.shape != (55, 3) or not np.isfinite(joints).all():
                    raise ValueError(f"Expected 55 finite calibration joints: {filename}")
                points = np.vstack([joints, vertices[::50]])
            for record in records:
                current = apply_camera(camera, record["capture"])
                if current != record:
                    raise ValueError(f"Calibration differs for {pose_id}/{record['id']}")
                checks[record["id"]] = check_projection(scene, camera, record, points)
            write_json(checks_path, checks)
        elif not is_base:
            actor, _, topology = load_actor(scene, filename, actor, topology)
        maximum = max(maximum, *(check["projection_max_px"] for check in checks.values()))

        for record in records:
            path = directory / f"{record['id']}.png"
            if is_base:
                copy_base_image(args.base_dataset / "views" / pose_id / path.name, path, complete_png)
            elif not complete_png(path):
                if args.new_image_limit is not None and rendered >= args.new_image_limit:
                    progress(pose_id)
                    return
                current = apply_camera(camera, record["capture"])
                if current != record:
                    raise ValueError(f"Calibration differs during render of {pose_id}/{record['id']}")
                render_image(scene, path, complete_png)
                rendered += 1
            completed += 1
            if completed % 24 == 0:
                progress(pose_id)
        progress(pose_id)
    write_json(manifest_path, {**config, "complete": True, "projection_max_px": maximum,
                               "seconds": perf_counter() - started})
    print("RESULT " + json.dumps({"images": completed, "projection_max_px": maximum,
                                  "rendered_this_run": rendered,
                                  "seconds": perf_counter() - started}), flush=True)


def preview(args, rows, scene_sha):
    import bpy
    import numpy as np
    from export_scene import chair_signature, frame_viewport, place_camera, load_mesh, verify_saved_scene

    selections = args.preview_ids or sorted(rows)
    config = {"format_version": 1, "preview": True, "width": PREVIEW_SIZE, "height": PREVIEW_SIZE,
              "views": list(REVIEW_DIRECTIONS), "poses": selections,
              "families": {name: rows[name]["family"] for name in rows}, "review_pose": args.review_pose,
              "expected_images": len(selections) * len(REVIEW_DIRECTIONS), "source_blend_sha256": scene_sha,
              "geometry_manifest_sha256": digest(args.geometry / "manifest.json"),
              "geometry_sha256": {name: digest(args.geometry / row["geometry"]) for name, row in rows.items()}}
    output = args.output
    manifest_path = output / "manifest.json"
    require_matching_config(manifest_path, config)
    write_json(manifest_path, {**config, "complete": False})
    scene, _ = prepare_scene("BLENDER_EEVEE", 16)
    scene.render.resolution_x = scene.render.resolution_y = PREVIEW_SIZE
    bpy.context.view_layer.update()
    chair = chair_signature()
    bounds = np.concatenate([*chair.values(), *(
        load_mesh(args.geometry / row["geometry"])[0] for row in rows.values())])
    actor = topology = None
    completed = 0
    started = perf_counter()
    for name in config["poses"]:
        actor, _, topology = load_actor(scene, args.geometry / rows[name]["geometry"], actor, topology)
        directory = output / "views" / name
        directory.mkdir(parents=True, exist_ok=True)
        for view, direction in REVIEW_DIRECTIONS.items():
            path = directory / f"{view}.png"
            if not valid_preview_png(path):
                center = place_camera(scene, bounds, direction)
                render_image(scene, path, valid_preview_png)
            completed += 1
        print(f"PREVIEW {name} {completed}/{config['expected_images']}", flush=True)
    scene_path = output / f"{args.review_pose}.blend"
    if not scene_path.exists():
        actor, _, topology = load_actor(scene, args.geometry / rows[args.review_pose]["geometry"], actor, topology)
        center = place_camera(scene, bounds, REVIEW_DIRECTIONS["three_quarter"])
        frame_viewport(scene, center)
        scene.name = f"Azimuth | {args.review_pose} | {rows[args.review_pose]['family']}"
        scene.render.filepath = f"//views/{args.review_pose}/three_quarter.png"
        temporary = temporary_path(scene_path)
        bpy.context.preferences.filepaths.save_version = 0
        if "FINISHED" not in bpy.ops.wm.save_as_mainfile(filepath=str(temporary), copy=True):
            raise RuntimeError("Could not save preview scene")
        publish(temporary, scene_path)
    vertices, faces = load_mesh(args.geometry / rows[args.review_pose]["geometry"])
    preview_delta = verify_saved_scene(scene_path, chair, vertices, faces)
    write_json(manifest_path, {**config, "complete": True, "review_blend": scene_path.name,
                               "review_max_vertex_delta_m": preview_delta,
                               "seconds": perf_counter() - started})
    print("RESULT " + json.dumps({"images": completed, "preview": True,
                                  "seconds": perf_counter() - started}), flush=True)


def write_contact_sheets(output):
    from PIL import Image, ImageDraw, ImageFont

    manifest = read_json(output / "manifest.json")
    if manifest.get("preview") is not True or manifest.get("complete") is not True:
        raise ValueError("Contact sheets require a completed preview")
    pose_ids = manifest["poses"]
    views = manifest["views"]
    tile, gutter, caption, rows_per_page = 300, 12, 27, 4
    font = ImageFont.load_default(size=16)
    for index in range(0, len(pose_ids), rows_per_page):
        batch = pose_ids[index:index + rows_per_page]
        width = len(views) * (tile + gutter) + gutter
        height = len(batch) * (tile + caption + gutter) + 2 * caption + gutter
        sheet = Image.new("RGB", (width, height), "#171923")
        draw = ImageDraw.Draw(sheet)
        for col, view in enumerate(views):
            x = gutter + col * (tile + gutter)
            draw.text((x, gutter), view.replace("_", " ").title(), fill="white", font=font)
        for row, name in enumerate(batch):
            y = 2 * caption + row * (tile + caption + gutter)
            draw.text((gutter, y - caption), f"{name}   {manifest['families'][name]}", fill="white", font=font)
            for col, view in enumerate(views):
                with Image.open(output / "views" / name / f"{view}.png") as source:
                    resized = source.convert("RGB").resize((tile, tile), Image.Resampling.LANCZOS)
                sheet.paste(resized, (gutter + col * (tile + gutter), y))
        path = output / f"contact_sheet_{index // rows_per_page + 1:02d}.png"
        temporary = temporary_path(path)
        sheet.save(temporary)
        publish(temporary, path)
    print(f"RESULT contact sheets: {output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path)
    parser.add_argument("--geometry", type=Path)
    parser.add_argument("--base-dataset", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--preview", action="store_true")
    parser.add_argument("--preview-ids", nargs="+", help="Preview a subset instead of all new poses")
    parser.add_argument("--review-pose", help="Save a .blend for this one preview pose")
    parser.add_argument("--new-image-limit", type=int)
    parser.add_argument("--contact-sheets", action="store_true",
                        help="Use project Python with Pillow on an already completed preview")
    tokens = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
    args = parser.parse_args(tokens)
    args.output = args.output.resolve()
    if args.contact_sheets:
        write_contact_sheets(args.output)
        return
    if not args.project or not args.geometry or (not args.preview and not args.base_dataset):
        parser.error("Provide --project and --geometry, plus --base-dataset for full capture")
    if args.new_image_limit is not None and (args.preview or args.new_image_limit < 0):
        parser.error("--new-image-limit must be nonnegative and used for full capture")
    if (args.preview_ids or args.review_pose) and not args.preview:
        parser.error("--preview-ids and --review-pose require --preview")
    args.project = args.project.resolve()
    args.geometry = args.geometry.resolve()
    sources = [args.geometry, args.project / "model", args.project / "data" / "training" / "pilot_geometry"]
    if args.base_dataset:
        args.base_dataset = args.base_dataset.resolve()
        sources.append(args.base_dataset)
    if any(args.output.is_relative_to(source) or source.is_relative_to(args.output) for source in sources):
        parser.error("Output must be separate from all source directories")
    sys.path[:0] = [str(args.project / "code"), str(args.project / "code" / "blender")]
    expanded, rows = read_geometry(args.geometry, None if args.preview else args.project)
    scene_sha = verify_loaded_scene(args.project)
    args.output.mkdir(parents=True, exist_ok=True)
    with capture_lock(args.output):
        if args.preview:
            selected = args.preview_ids or sorted(rows)
            if len(selected) != len(set(selected)) or not set(selected) <= rows.keys():
                parser.error("--preview-ids must be unique expanded poses")
            args.review_pose = args.review_pose or selected[0]
            if args.review_pose not in selected:
                parser.error("--review-pose must be one of the selected poses")
            preview(args, rows, scene_sha)
        else:
            capture(args, expanded, rows, scene_sha)


if __name__ == "__main__":
    main()
