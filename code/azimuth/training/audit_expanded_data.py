"""Independently audit the Azimuth 36-pose shared-camera dataset, read-only."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image


SPLITS = ("train", "validation", "test")
PILOT_IDS = {f"pilot_{index:03d}" for index in range(1, 13)}
NEW_IDS = {f"seated_{index:03d}" for index in range(1, 25)}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def file_hash(path):
    with path.open("rb") as source:
        digest = sha256()
        while block := source.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def check_partition(name, groups, expected_ids, counts, errors):
    flattened = [item for subset in SPLITS for item in groups[subset]]
    if (set(groups) != set(SPLITS) or set(flattened) != expected_ids
            or len(flattened) != len(expected_ids)
            or tuple(len(groups[subset]) for subset in SPLITS) != counts):
        errors.append(f"Incorrect coverage, counts, or disjointness in {name} partitions")


def camera_from_spec(record):
    spec = record["capture"]
    location = np.asarray(spec["location"], dtype=float)
    forward = np.asarray(spec["target"], dtype=float) - location
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0., 0., 1.])
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    roll = np.deg2rad(spec["roll_deg"])
    cosine, sine = np.cos(roll), np.sin(roll)
    rotation = np.stack([cosine * right - sine * down, sine * right + cosine * down, forward])
    width, height = record["width"], record["height"]
    focal = float(spec["lens_mm"]) * width / 36.
    intrinsic = np.array([[focal, 0., width / 2], [0., focal, height / 2], [0., 0., 1.]])
    return intrinsic, rotation, -rotation @ location


def audit_camera_table(dataset, base, manifest, baseline, errors):
    raw = (dataset / "cameras.json").read_bytes()
    if raw != (base / "cameras.json").read_bytes():
        errors.append("Camera JSON bytes differ from multiview_v2")
    records = json.loads(raw)
    by_id = {record["id"]: record for record in records}
    if len(records) != 1152 or len(by_id) != len(records) or manifest["views_per_pose"] != len(by_id):
        errors.append("Expected exactly 1152 distinct camera IDs")
    if any(not view or Path(view).name != view or view in (".", "..") for view in by_id):
        raise ValueError("Unsafe camera ID in the shared table")
    if sha256(json.dumps(records, sort_keys=True).encode()).hexdigest() != manifest["cameras_sha256"]:
        errors.append("Shared camera table does not match the manifest checksum")
    check_partition("camera", manifest["camera_splits"], set(by_id), (1080, 36, 36), errors)
    for key in ("width", "height", "seed", "engine", "samples", "source_blend_sha256", "camera_splits",
                "cameras_sha256"):
        if manifest[key] != baseline[key]:
            errors.append(f"Inherited field differs from multiview_v2: {key}")
    matrices = {}
    deltas = []
    for view, record in by_id.items():
        k, r, t = (np.asarray(record[key], dtype=np.float64) for key in ("K", "R", "t"))
        model_k, model_r, model_t = camera_from_spec(record)
        delta = [np.max(np.abs(value - expected)) for value, expected in zip((k, r, t), (model_k, model_r, model_t))]
        if ((record["width"], record["height"]) != (256, 192)
                or record["capture"]["id"] != view or record["image"] != f"images/{view}.png"
                or record["distortion"] != [0.] * 5
                or not np.all(np.isfinite(delta))
                or not np.allclose(r @ r.T, np.eye(3), atol=1e-6, rtol=0.)
                or abs(np.linalg.det(r) - 1.) > 1e-6
                or np.any(np.array(delta) > [1e-4, 1e-6, 1e-5])):
            errors.append(f"Invalid matrix or capture geometry for camera {view}")
        matrices[view] = ((k, r, t), (model_k, model_r, model_t))
        deltas.append(delta)
    summary = dict(zip(("intrinsic_max_px", "rotation_max", "translation_max_m"),
                       np.asarray(deltas).max(axis=0).tolist()))
    return by_id, matrices, summary


def audit_catalog(project, manifest, baseline, geometry, errors):
    expanded_path = geometry / "manifest.json"
    expanded = read_json(expanded_path)
    if expanded["format_version"] != 1 or not expanded["complete"]:
        errors.append("Expected a complete approved geometry manifest")
    if file_hash(expanded_path) != manifest["geometry_manifest_sha256"]:
        errors.append("Expanded geometry manifest hash does not match the dataset")
    if file_hash(project / "model" / "seated.blend") != manifest["source_blend_sha256"]:
        errors.append("Seated Blender source hash does not match the dataset")
    model_path = project / "model" / "smplx" / "SMPLX_NEUTRAL.npz"
    model_hash = file_hash(model_path)
    source_hashes = {model_path.name: model_hash,
                     **{name: file_hash(project / "model" / name) for name in ("chair.json", "seated_pose.npz")}}
    for name, digest in source_hashes.items():
        if digest != expanded["source_sha256"][name]:
            errors.append(f"Reference source hash differs from the expanded geometry manifest: {name}")

    all_ids = PILOT_IDS | NEW_IDS
    catalog = manifest["pose_files"]
    if (set(manifest["poses"]) != all_ids or len(manifest["poses"]) != len(all_ids)
            or set(catalog) != all_ids or set(manifest["sources"]) != all_ids):
        raise ValueError("Missing, repeated, or unapproved pose ID in dataset catalog")
    expanded_rows = {row["pose_id"]: row for row in expanded["poses"]}
    if set(expanded_rows) != NEW_IDS or len(expanded["poses"]) != len(NEW_IDS):
        raise ValueError("Missing, repeated, or unapproved pose ID in expanded geometry manifest")
    pilot_split = read_json(project / "data" / "training" / "pilot" / "manifest.json")["split"]
    if baseline["pose_splits"] != pilot_split or set(baseline["poses"]) != PILOT_IDS:
        errors.append("Frozen pose IDs or split differ from the original pilot manifest")
    new_split = expanded["pose_splits"]
    split = manifest["pose_splits"]
    check_partition("pilot pose", pilot_split, PILOT_IDS, (8, 2, 2), errors)
    check_partition("new pose", new_split, NEW_IDS, (16, 4, 4), errors)
    check_partition("combined pose", split, all_ids, (24, 6, 6), errors)
    if any(split[name] != pilot_split[name] + new_split[name] for name in SPLITS):
        errors.append("Expanded dataset must preserve the original ordering and approved pose splits")
    groups = {name: [catalog[pose]["group_id"] for pose in split[name]] for name in SPLITS}
    check_partition("pose source group", groups, all_ids, (24, 6, 6), errors)

    paths = {}
    seen_hashes = {"label": {}, "geometry": {}}
    for pose, record in catalog.items():
        new = pose in NEW_IDS
        directory = geometry if new else project / "data" / "training" / "pilot_geometry"
        mesh, label = directory / f"{pose}.npz", directory / f"{pose}_pose.npz"
        expected_record = {"geometry": mesh.relative_to(project).as_posix(),
                           "label": label.relative_to(project).as_posix(),
                           "origin": "expanded" if new else "pilot", "group_id": pose}
        if record != expected_record or not all(path.resolve().is_relative_to(project) for path in (mesh, label)):
            raise ValueError(f"Incorrect catalog paths, origin, or group for {pose}")
        if new:
            row = expanded_rows[pose]
            if (row["group_id"], row["geometry"], row["pose"]) != (pose, mesh.name, label.name):
                errors.append(f"Invalid expanded geometry provenance for {pose}")
            approved = {"": row["sha256"]["geometry"], "_pose": row["sha256"]["pose"]}
        else:
            approved = baseline["sources"][pose]
        actual = {"": file_hash(mesh), "_pose": file_hash(label)}
        if actual != manifest["sources"][pose] or actual != approved:
            errors.append(f"Geometry or label hash differs from approved source for {pose}")
        for kind, digest in (("geometry", actual[""]), ("label", actual["_pose"])):
            if digest in seen_hashes[kind]:
                errors.append(f"Identical {kind} bytes for {pose} and {seen_hashes[kind][digest]}")
            seen_hashes[kind][digest] = pose
        paths[pose] = mesh, label
    counts = {"pose_split": {name: len(split[name]) for name in SPLITS},
              "expanded_pose_split": {name: len(new_split[name]) for name in SPLITS},
              "camera_split": {name: len(manifest["camera_splits"][name]) for name in SPLITS},
              "unique_source_groups": len({group for items in groups.values() for group in items}),
              "restricted_training_images": len(pilot_split["train"]) * len(manifest["camera_splits"]["train"]),
              "expanded_training_images": len(split["train"]) * len(manifest["camera_splits"]["train"])}
    return paths, model_path, model_hash, counts


def project_points(points, matrices):
    intrinsic, rotation, translation = matrices
    camera_points = points @ rotation.T + translation
    uvz = camera_points @ intrinsic.T
    return uvz[:, :2] / uvz[:, 2:], camera_points[:, 2].min()


def audit_geometry(project, dataset, base, paths, model_path, cameras, matrices, manifest, errors, preflight):
    sys.path.insert(0, str(project / "code"))
    import torch
    from azimuth.body import BodyModel, load_pose

    torch.set_num_threads(4)
    model = BodyModel(model_path)
    body, crops = {}, defaultdict(Counter)
    exact_labels, exact_meshes = {}, {}
    checked, check_differences = 0, 0
    reported_max, independent_max, minimum_depth = 0., 0., None
    for pose, (mesh_path, label_path) in paths.items():
        pose_native, translation_native = load_pose(label_path)
        with np.load(mesh_path, allow_pickle=False) as mesh:
            vertices, joints = mesh["vertices"], mesh["joints_m"]
            if (vertices.shape != (10475, 3) or joints.shape != (55, 3)
                    or not np.isfinite(vertices).all() or not np.isfinite(joints).all()):
                raise ValueError(f"Invalid archived vertices or joints for {pose}")
            native_exact = (np.array_equal(mesh["pose_native"], pose_native)
                            and np.array_equal(mesh["translation_native_m"], translation_native))
            faces_exact = np.array_equal(mesh["faces"], model.faces)
        for kind, digest, seen in (("native label", sha256(pose_native.tobytes() + translation_native.tobytes()).digest(),
                                    exact_labels), ("archived vertices", sha256(vertices.tobytes()).digest(), exact_meshes)):
            if digest in seen:
                errors.append(f"Identical {kind} values for {pose} and {seen[digest]}")
            seen[digest] = pose
        with torch.no_grad():
            rebuilt, rebuilt_joints = model(torch.from_numpy(pose_native), torch.from_numpy(translation_native))
        vertex_max = float(np.linalg.norm(rebuilt.numpy() - vertices, axis=1).max())
        joint_max = float(np.linalg.norm(rebuilt_joints.numpy() - joints, axis=1).max())
        if not (vertex_max <= 1e-6 and joint_max <= 1e-6 and faces_exact and native_exact):
            errors.append(f"Pose labels, archived native parameters, or SMPL-X meshes disagree for {pose}")
        body[pose] = {"vertex_max_m": vertex_max, "joint_max_m": joint_max,
                      "face_topology_exact": faces_exact, "native_parameters_exact": native_exact}
        if preflight:
            continue
        checks = read_json(dataset / "views" / pose / "checks.json")
        if set(checks) != set(cameras):
            errors.append(f"Missing or unexpected camera IDs in projection checks for {pose}")
        if pose in PILOT_IDS:
            old = read_json(base / "views" / pose / "checks.json")
            check_differences += sum(checks.get(view) != old.get(view) for view in checks.keys() | old.keys())
        points = np.vstack((joints, vertices[::50]))
        for view in checks.keys() & cameras.keys():
            check, record = checks[view], cameras[view]
            recorded, independent = matrices[view]
            uv, depth = project_points(points, recorded)
            uv_independent, independent_depth = project_points(points, independent)
            projection_delta = float(np.linalg.norm(uv - uv_independent, axis=1).max())
            in_frame = ((uv >= 0) & (uv < [record["width"], record["height"]])).all(axis=1)
            fraction = float(in_frame[55:].mean())
            pixel_error = check["projection_max_px"]
            if (min(depth, independent_depth) <= .03 or check["joint_count"] != 55
                    or check["joint_in_frame_count"] != int(in_frame[:55].sum())
                    or not abs(check["sampled_surface_in_frame_fraction"] - fraction) <= 1e-9
                    or not 0. <= pixel_error <= .01 or not projection_delta <= .01):
                errors.append(f"Invalid framing or projection check for {pose}/{view}")
            depth = float(min(depth, independent_depth))
            minimum_depth = depth if minimum_depth is None else min(depth, minimum_depth)
            reported_max = max(reported_max, pixel_error)
            independent_max = max(independent_max, projection_delta)
            origin = "pilot" if pose in PILOT_IDS else "expanded"
            for key in ("all", origin, f"{origin}/{record['capture']['framing']}"):
                group = crops[key]
                group["frames"] += 1
                group["surface_sample_cropped"] += fraction < 1.
                group["surface_fraction_below_0_98"] += fraction < .98
                group["joint_cropped"] += bool(~in_frame[:55].all())
            checked += 1
    if not preflight and (checked != 41472 or abs(manifest["projection_max_px"] - reported_max) > 1e-9):
        errors.append("Projection check coverage or reported maximum differs from the complete manifest")
    if check_differences:
        errors.append(f"{check_differences} inherited projection checks differ from multiview_v2")
    return {"smplx_reconstruction_by_pose": body, "audited_projection_checks": checked,
            "renderer_reported_projection_max_px": reported_max,
            "analytical_camera_projection_difference_max_px": independent_max,
            "min_projected_depth_m": minimum_depth,
            "changed_inherited_projection_checks": check_differences,
            "crop_counts": dict(crops)}


def audit_image(path, expected_size):
    try:
        data = path.read_bytes()
        with Image.open(BytesIO(data)) as image:
            if (image.format, image.mode, image.size) != ("PNG", "RGB", expected_size):
                raise ValueError(f"unexpected format, mode, or size: {image.format}, {image.mode}, {image.size}")
            image.verify()
        with Image.open(BytesIO(data)) as image:
            image.load()
            lo, hi = image.convert("L").getextrema()
            if hi - lo < 5:
                raise ValueError("nearly uniform frame")
            pixels = sha256(image.tobytes()).hexdigest()
        return path.stem, sha256(data).hexdigest(), pixels, None
    except (OSError, ValueError, SyntaxError) as exc:
        return path.stem, None, None, str(exc)


def audit_images(dataset, base, manifest, cameras, historical, errors):
    hashes, pixel_groups = {}, defaultdict(list)
    bad, missing, extra, inherited_differences = [], [], [], []
    size = (manifest["width"], manifest["height"])
    old_keys = {f"{pose}/{view}" for pose in PILOT_IDS for view in cameras}
    if set(historical) != old_keys:
        errors.append("Historical image hash inventory does not contain the exact 13824 inherited frames")
    views = dataset / "views"
    extra.extend(path.name for path in views.iterdir() if path.is_dir() and path.name not in manifest["poses"])
    inherited_matching = 0
    with ThreadPoolExecutor(max_workers=4) as workers:
        for pose in manifest["poses"]:
            directory = views / pose
            found = {path.stem: path for path in directory.glob("*.png") if path.is_file()}
            missing.extend(f"{pose}/{view}" for view in sorted(set(cameras) - found.keys()))
            extra.extend(f"{pose}/{view}" for view in sorted(found.keys() - set(cameras)))
            expected = [found[view] for view in cameras if view in found]
            jobs = workers.map(audit_image, expected, [size] * len(expected))
            for view, digest, pixels, error in jobs:
                key = f"{pose}/{view}"
                if error:
                    bad.append({"frame": key, "reason": error})
                    continue
                hashes[key] = digest
                pixel_groups[pixels].append(key)
                if pose in PILOT_IDS:
                    original = base / "views" / pose / f"{view}.png"
                    if not original.is_file() or digest != historical.get(key) or digest != file_hash(original):
                        inherited_differences.append(key)
                    else:
                        inherited_matching += 1
            print(f"Decoded {len(hashes):,}/41,472 after {pose}", flush=True)
    repeats = [keys for keys in pixel_groups.values() if len(keys) > 1]
    if len(hashes) != 41472 or bad or missing or extra or repeats:
        errors.append(f"Image inventory failed: {len(hashes)} decoded, {len(bad)} invalid, {len(missing)} missing, "
                      f"{len(extra)} unexpected, {len(repeats)} groups with identical decoded RGB pixels")
    if inherited_matching != 13824:
        errors.append(f"Only {inherited_matching}/13824 inherited images agree with both known sources")
    return {"decoded_count": len(hashes), "missing_count": len(missing), "bad_count": len(bad),
            "unexpected_count": len(extra), "identical_rgb_group_count": len(repeats),
            "first_20_missing": missing[:20], "first_20_bad": bad[:20], "first_20_unexpected": extra[:20],
            "first_20_identical_rgb_groups": repeats[:20], "inherited_bytes_match_count": inherited_matching,
            "first_20_inherited_differences": inherited_differences[:20],
            "hash_inventory_sha256": sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()}, hashes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", required=True, type=Path)
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--base-dataset", type=Path)
    parser.add_argument("--geometry", type=Path)
    parser.add_argument("--base-image-hashes", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--preflight", action="store_true", help="Only audit camera table and geometry sources")
    args = parser.parse_args()
    project = args.project.resolve()
    training = project / "data" / "training"
    dataset = (args.dataset or training / "multiview_poses_v1").resolve()
    base = (args.base_dataset or training / "multiview_v2").resolve()
    geometry = (args.geometry or training / "expanded_pose_geometry").resolve()
    output = args.output.resolve()
    if any(output.is_relative_to(directory) for directory in (dataset, base, geometry)):
        parser.error("Output must be outside all input directories")
    output.mkdir(parents=True, exist_ok=True)
    errors = []
    report = {"dataset": str(dataset), "base_dataset": str(base), "preflight": args.preflight, "errors": errors}
    try:
        manifest = read_json(dataset / "manifest.json")
        baseline = read_json(base / "manifest.json")
        report["complete_manifest"] = manifest["complete"]
        report["expected_images"] = manifest["expected_images"]
        if (manifest["format_version"] != 2 or manifest["preview"] is not False
                or manifest["expected_images"] != 41472 or (manifest["width"], manifest["height"]) != (256, 192)
                or (manifest["complete"] is not True and not args.preflight)):
            errors.append("Expected the complete full-resolution 41472-frame format-2 manifest")
        if (baseline["complete"] is not True or baseline["preview"] is not False
                or baseline["expected_images"] != 13824 or manifest["base_dataset"] != {
                    "directory": base.relative_to(project).as_posix(), "camera_count": 1152,
                    "manifest_sha256": file_hash(base / "manifest.json")}):
            errors.append("Frozen multiview_v2 dataset does not match declared provenance")
        cameras, matrices, report["camera_calibration"] = audit_camera_table(dataset, base, manifest, baseline, errors)
        paths, model_path, report["smplx_model_sha256"], report["counts"] = audit_catalog(
            project, manifest, baseline, geometry, errors)
        report["geometry"] = audit_geometry(project, dataset, base, paths, model_path, cameras, matrices, manifest,
                                            errors, args.preflight)
        if not args.preflight:
            report["images"], hashes = audit_images(dataset, base, manifest, cameras,
                                                    read_json(args.base_image_hashes), errors)
            (output / "image_hashes.json").write_text(json.dumps(hashes, indent=2) + "\n", encoding="utf-8")
    except (OSError, KeyError, ValueError, TypeError, IndexError, RuntimeError) as exc:
        errors.append(f"Audit interrupted: {type(exc).__name__}: {exc}")
    (output / "audit_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Audit {'preflight' if args.preflight else 'full'} recorded {len(errors)} error(s) in {output}")
    for message in errors[:20]:
        print(message)
    return bool(errors)


if __name__ == "__main__":
    raise SystemExit(main())
