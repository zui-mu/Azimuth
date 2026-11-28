"""Offline original-CAD pinhole conditions and fixed-support prompt manifests."""
from argparse import ArgumentParser
from collections.abc import Mapping
from hashlib import file_digest, sha256
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


DEFAULT_VIEWS = ((.65, .84, .54), (-.70, .64, .80))
BASE_APPEARANCE = {
    "lighting": "diffuse neutral studio light",
    "background": "plain matte gray backdrop",
    "clothing": "plain neutral clothing",
}
DEFAULT_CHANGE = {"lighting": "soft directional light from camera left"}
SOFT_POSE_AXES = {
    "torso_lean_deg": "forward torso lean",
    "left_elbow_flex_deg": "left elbow flexion",
    "right_elbow_flex_deg": "right elbow flexion",
}


def _mesh(vertices, faces):
    vertices = np.asarray(vertices, dtype="<f8", order="C")
    face_array = np.asarray(faces)
    if (vertices.ndim != 2 or vertices.shape[1] != 3 or len(vertices) < 3
            or not np.isfinite(vertices).all()):
        raise ValueError("Expected finite Nx3 metric CAD vertices")
    if (face_array.ndim != 2 or face_array.shape[1] != 3 or not len(face_array)
            or not np.issubdtype(face_array.dtype, np.integer)
            or face_array.min() < 0 or face_array.max() >= len(vertices)):
        raise ValueError("Expected original zero-based integer CAD triangles")
    return vertices, np.ascontiguousarray(face_array, dtype="<i8")


def _camera(vertices, directions, size, fov_x_deg, padding):
    width, height = size
    focal = (width * .5) / np.tan(np.deg2rad(fov_x_deg) * .5)
    k = np.array([[focal, 0., width / 2], [0., focal, height / 2], [0., 0., 1.]])
    low, high = vertices.min(axis=0), vertices.max(axis=0)
    span = high - low
    target = low + span * .5
    normalized = vertices - target
    clearance = max(float(np.max(span)) * 1e-9, 1e-8)
    limit = (np.asarray(size) * (.5 - padding)) / focal
    cameras = []
    for offset in directions:
        forward = -offset / np.linalg.norm(offset)
        up = np.array([0., 0., 1.])
        if abs(forward @ up) > .999999:
            up = np.array([0., 1., 0.])
        right = np.cross(forward, up)
        right /= np.linalg.norm(right)
        down = np.cross(forward, right)
        rotation = np.vstack((right, down, forward))
        local = normalized @ rotation.T
        required = (np.abs(local[:, :2]) / limit) - local[:, 2, None]
        distance = float(max(required.max(), -local[:, 2].min()) + clearance)
        center = target - distance * forward
        translation = -rotation @ center
        cameras.append((k, rotation, translation, target, distance, center))
    return cameras


def _raster(vertices, faces, size, camera):
    """Rasterize original triangles with a reciprocal camera-Z depth test."""
    width, height = size
    k, rotation, _, target, distance, _ = camera
    xyz = (vertices - target) @ rotation.T
    xyz[:, 2] += distance
    z = xyz[:, 2]
    invz = np.zeros_like(z)
    np.divide(1., z, out=invz, where=z > 0)
    uv = xyz[:, :2] * invz[:, None] * k[0, 0] + k[:2, 2]
    triangles = uv[faces]

    # Pixel coordinates have their origin at the image corner. Test centres at i + 0.5.
    low = np.maximum(np.ceil(triangles.min(axis=1) - .5).astype(int), [0, 0])
    high = np.minimum(np.floor(triangles.max(axis=1) - .5).astype(int) + 1, [width, height])
    face_map = np.full((height, width), -1, dtype=np.int64)
    inverse_depth = np.zeros((height, width), dtype=np.float64)
    reciprocal_z = invz[faces]
    for index in np.flatnonzero(np.all(high > low, axis=1)):
        a, b, c = triangles[index]
        ab, ac = b - a, c - a
        determinant = ab[0] * ac[1] - ab[1] * ac[0]
        if abs(determinant) < 1e-12:
            continue
        x0, y0 = low[index]
        x1, y1 = high[index]
        x = np.arange(x0, x1)[None, :] + .5 - a[0]
        y = np.arange(y0, y1)[:, None] + .5 - a[1]
        u = (x * ac[1] - y * ac[0]) / determinant
        v = (y * ab[0] - x * ab[1]) / determinant
        za, zb, zc = reciprocal_z[index]
        candidate = za + u * (zb - za) + v * (zc - za)
        block = inverse_depth[y0:y1, x0:x1]
        nearer = (u >= -1e-10) & (v >= -1e-10) & (u + v <= 1 + 1e-10) & (candidate > block)
        block[nearer] = candidate[nearer]
        face_map[y0:y1, x0:x1][nearer] = index
    mask = face_map >= 0
    if not mask.any():
        raise ValueError("No triangle covers a pixel in a requested view")
    depth = np.zeros_like(inverse_depth)
    np.divide(1., inverse_depth, out=depth, where=mask)
    return face_map, depth, mask


def _rgb(vertices, faces, face_map, mask):
    triangles = vertices[faces]
    normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    lengths = np.linalg.norm(normals, axis=1, keepdims=True)
    normals /= np.maximum(lengths, np.finfo(float).tiny)
    light = np.array([.36, .47, .806])
    light /= np.linalg.norm(light)
    # Orient open CAD patches consistently in shading without culling or changing the mesh.
    intensity = .48 + .52 * np.abs(normals @ light)
    colors = np.round(intensity[:, None] * [110, 157, 190]).astype(np.uint8)
    rgb = np.empty((*mask.shape, 3), dtype=np.uint8)
    rgb[:] = (245, 247, 250)
    rgb[mask] = colors[face_map[mask]]
    return rgb


def _outer_contour(mask):
    # All rendered objects have a frame margin, so (0, 0) is exterior background.
    image = Image.fromarray(mask.astype(np.uint8)).copy()
    ImageDraw.floodfill(image, (0, 0), 2)
    exterior = np.asarray(image) == 2
    padded = np.pad(exterior, 1, constant_values=True)
    near_exterior = (padded[:-2, 1:-1] | padded[2:, 1:-1]
                     | padded[1:-1, :-2] | padded[1:-1, 2:])
    return mask & near_exterior


def _hash(path):
    with Path(path).open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def _artifact(path, root):
    return {"path": path.relative_to(root).as_posix(), "sha256": _hash(path)}


def _write_json(path, data):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def projection_bounds(points, view):
    """Summarize one original metric point set in a saved camera."""
    width, height = view["width"], view["height"]
    r, t, k = (np.asarray(view[key]) for key in ("R", "t", "K"))
    camera = np.asarray(points, dtype=float) @ r.T + t
    if not np.all(camera[:, 2] > 0):
        return {"all_in_frame": False, "positive_depth": False}
    homogeneous = camera @ k.T
    pixels = homogeneous[:, :2] / homogeneous[:, 2:]
    lower, upper = pixels.min(axis=0), pixels.max(axis=0)
    margin = float(min(lower.min(), (np.array([width, height]) - upper).min()))
    return {"all_in_frame": margin >= 0, "positive_depth": True,
            "pixel_bounds": [lower.tolist(), upper.tolist()], "image_margin_px": margin,
            "depth_range_m": [float(camera[:, 2].min()), float(camera[:, 2].max())]}


def render_conditions(vertices, faces, output: Path, *, view_directions=DEFAULT_VIEWS,
                      image_size=(640, 512), fov_x_deg=50., padding=.08, depth_png=False,
                      framing_xyz_m=None):
    """Render a fresh directory of calibrated, original-CAD input conditions.

    Arrays use furniture-frame metres and +Z up. View directions point from the
    target to the camera in furniture axes. The returned dictionary is also
    saved as conditions.json. Files referenced by a view use relative paths.
    A zero depth is background, and positive float64 NPY depth is OpenCV
    camera Z. PNG depth, when requested, is a separately documented quantization.
    Optional framing_xyz_m is an additional metric point set for camera fit only.
    """
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(output)
    vertices, faces = _mesh(vertices, faces)
    size = tuple(image_size)
    if len(size) != 2 or any(type(v) is not int or v < 32 for v in size):
        raise ValueError("image_size must contain two integer dimensions of at least 32")
    if not 1 < fov_x_deg < 175 or not 0 < padding < .45:
        raise ValueError("Expected a finite pinhole FOV and positive framing margin")
    directions = np.asarray(view_directions, dtype=float)
    if (directions.ndim != 2 or directions.shape[1] != 3 or not len(directions)
            or not np.isfinite(directions).all()
            or np.any(np.linalg.norm(directions, axis=1) < 1e-12)):
        raise ValueError("Expected nonzero finite camera directions")
    fit = vertices[np.unique(faces)]
    framing = None
    if framing_xyz_m is not None:
        framing = np.asarray(framing_xyz_m, dtype="<f8", order="C")
        if (framing.ndim != 2 or framing.shape[1] != 3 or not len(framing)
                or not np.isfinite(framing).all()):
            raise ValueError("framing_xyz_m must be a nonempty finite Nx3 array")
        fit = np.concatenate((fit, framing), axis=0)
    cameras = _camera(fit, directions, size, fov_x_deg, padding)
    images = []
    for camera in cameras:
        face_map, depth, mask = _raster(vertices, faces, size, camera)
        images.append((depth, mask, _rgb(vertices, faces, face_map, mask), _outer_contour(mask)))

    output.mkdir(parents=True, exist_ok=False)
    geometry_path = output / "geometry.npz"
    np.savez(geometry_path, vertices=vertices, faces=faces)
    geometry_hash = sha256(vertices.tobytes() + faces.tobytes()).hexdigest()
    views = []
    for index, ((k, rotation, t, _, _, center), (depth, mask, rgb, contour)) in enumerate(
            zip(cameras, images, strict=True), start=1):
        view_id = f"view_{index:02d}"
        paths = {name: output / f"{view_id}_{suffix}" for name, suffix in (
            ("rgb", "rgb.png"), ("mask", "mask.png"), ("contour", "contour.png"), ("depth", "depth_m.npy"),
        )}
        Image.fromarray(rgb).save(paths["rgb"])
        Image.fromarray(mask.astype(np.uint8) * 255).save(paths["mask"])
        Image.fromarray(contour.astype(np.uint8) * 255).save(paths["contour"])
        np.save(paths["depth"], depth, allow_pickle=False)
        view = {
            "id": view_id, "width": size[0], "height": size[1],
            "K": k.tolist(), "R": rotation.tolist(), "t": t.tolist(), "distortion": [0.] * 5,
            "camera_center_m": center.tolist(),
            "foreground_pixels": int(mask.sum()), "outer_contour_pixels": int(contour.sum()),
            "depth_min_m": float(depth[mask].min()), "depth_max_m": float(depth.max()),
        }
        if depth_png:
            paths["depth_png"] = output / f"{view_id}_depth.png"
            metres_per_code = max(.001, float(depth.max()) / 65535)
            encoded = np.where(mask, np.clip(np.rint(depth / metres_per_code), 1, 65535), 0)
            Image.fromarray(encoded.astype(np.uint16)).save(paths["depth_png"])
            view["depth_png_m_per_code"] = metres_per_code
        view["files"] = {key: _artifact(value, output) for key, value in paths.items()}
        if framing is not None:
            view["framing_projection"] = projection_bounds(framing, view)
        views.append(view)

    manifest_path = output / "conditions.json"
    result = {
        "schema_version": 1, "manifest_path": manifest_path.as_posix(), "mesh_sha256": geometry_hash,
        "geometry": {**_artifact(geometry_path, output), "vertex_count": len(vertices),
                     "face_count": len(faces), "vertex_dtype": "little-endian float64",
                     "face_dtype": "little-endian int64"},
        "frame": "furniture", "units": "m", "up": [0, 0, 1], "known_forward": [0, 1, 0],
        "camera_convention": "world to OpenCV, x_cv = R @ x_furniture + t, sample pixel centres at (i + .5, j + .5)",
        "depth_convention": "float64 camera Z metres, zero outside mask",
        "contour_convention": "foreground pixels adjacent to four-connected exterior background",
        "fov_x_deg": float(fov_x_deg), "padding": float(padding), "views": views,
    }
    if framing is not None:
        framing_path = output / "framing_xyz_m.npy"
        np.save(framing_path, framing, allow_pickle=False)
        result["framing"] = {**_artifact(framing_path, output), "point_count": len(framing),
                             "purpose": "camera_fit_only_never_rendered"}
    _write_json(manifest_path, result)
    return result


def _read_document(value, directory):
    if isinstance(value, (str, Path)):
        path = directory / value
        data = path.read_bytes()
        return json.loads(data.decode("utf-8-sig")), {"path": path.resolve().as_posix(),
                                                     "sha256": sha256(data).hexdigest()}
    text = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    return value, {"sha256": sha256(text.encode()).hexdigest()}


def _condition_record(value, directory):
    if isinstance(value, Mapping):
        value = value["manifest_path"]
    condition, reference = _read_document(value, directory)
    root = Path(reference["path"]).parent
    artifacts = [condition["geometry"], *(a for view in condition["views"] for a in view["files"].values())]
    if "framing" in condition:
        artifacts.append(condition["framing"])
    for artifact in artifacts:
        path = (root / artifact["path"]).resolve()
        if not path.is_relative_to(root) or _hash(path) != artifact["sha256"]:
            raise ValueError(f"Condition artifact changed or escaped its manifest: {path}")
    vertices, faces = _read_cad(root / condition["geometry"]["path"])
    if sha256(vertices.tobytes() + faces.tobytes()).hexdigest() != condition["mesh_sha256"]:
        raise ValueError("Condition manifest hash differs from its original CAD arrays")
    return condition, reference


def _support_edges(certificate):
    fields = ("body_part", "surface", "role", "points_m")
    return [{field: row[field] for field in fields if field in row}
            for row in certificate["contacts"] if row.get("role") == "support" and row.get("status") == "pass"]


def _passing_certificate(certificate):
    checks = certificate["checks"]
    required = {"geometry", "contacts", "support"}
    return certificate.get("status") == "pass" and required <= checks.keys() and all(
        status == "pass" for status in checks.values()
    )


def _declares_support(sketch, support, hypothesis_id):
    required = {(item["body_part"], item["surface"]) for item in support}
    hypotheses = [h for h in sketch["hypotheses"] if hypothesis_id is None or h["id"] == hypothesis_id]
    for hypothesis in hypotheses:
        declared = {(edge["body_part"], edge["region_id"]) for edge in hypothesis["contacts"]
                    if edge.get("role") == "support"}
        if declared == required:
            return hypothesis["id"]
    raise ValueError("No supplied geometry-only hypothesis matches the certified fixed support")


def _prompt_rule(variant):
    scope, change = variant["scope"], variant["change"]
    if not isinstance(change, dict) or len(change) != 1:
        raise ValueError("Each prompt needs exactly one independent variable")
    variable, value = next(iter(change.items()))
    if scope == "appearance":
        if (variable not in BASE_APPEARANCE or not isinstance(value, str)
                or not value.strip() or value.strip() == BASE_APPEARANCE[variable]):
            raise ValueError("An appearance prompt needs a changed lighting, background or clothing value")
        text = f"Keep the anchor pose unchanged. Change only {variable} to {value.strip()}."
    elif scope == "soft_pose":
        if (variable not in SOFT_POSE_AXES or type(value) not in (int, float)
                or not np.isfinite(value) or not 0 < abs(value) <= 10):
            raise ValueError("Soft pose changes need one finite nonzero angle delta of at most 10 degrees")
        direction = "Increase" if value > 0 else "Decrease"
        text = (f"{direction} only {SOFT_POSE_AXES[variable]} by about {abs(value):g} degrees "
                "relative to the anchor pose. Maintain all verified contact constraints.")
    else:
        raise ValueError(f"Unknown prompt scope {scope!r}")
    return scope, change, text


def build_prompt_manifest(batch_summary, conditions, output: Path):
    """Write local inverse-prompt records for passing geometry-only cases.

    batch_summary is a JSON path or a mapping with cases. Passing rows declare
    geometry_only=True, a CAD-bound sketch, and an independent certificate with
    passing geometry/contacts/support checks and its support-contact rows.
    Sketch and certificate may be inline or JSON paths. condition_id defaults
    to the case ID and indexes a mapping of condition manifests. Each case may
    select a hypothesis_id and supply variants with a single change per prompt.
    """
    output = Path(output)
    document, batch_reference = _read_document(batch_summary, Path.cwd())
    base = Path(batch_reference["path"]).parent if "path" in batch_reference else Path.cwd()
    rows = document["cases"] if isinstance(document, Mapping) else document
    prompts, skipped = [], []
    seen = set()
    for row in rows:
        case_id = row["id"]
        if case_id in seen:
            raise ValueError(f"Duplicate condition case ID: {case_id}")
        seen.add(case_id)
        if row.get("status") != "pass" or row.get("geometry_only") is not True:
            skipped.append({"case_id": case_id, "reason": "not_certified_geometry_only"})
            continue
        certificate, proof = _read_document(row["certificate"], base)
        if not _passing_certificate(certificate):
            skipped.append({"case_id": case_id, "reason": "failed_independent_verification"})
            continue
        sketch, sketch_ref = _read_document(row["sketch"], base)
        condition_id = row.get("condition_id", case_id)
        condition, condition_ref = _condition_record(conditions[condition_id], base)
        if sketch.get("record_kind") != "cad_bound" or sketch.get("asset_sha256") != condition["mesh_sha256"]:
            raise ValueError(f"{case_id} sketch and condition use different original CAD")
        support = _support_edges(certificate)
        if not support:
            raise ValueError(f"{case_id} has no independently verified support edges")
        hypothesis = _declares_support(sketch, support, row.get("hypothesis_id"))
        if "path" not in sketch_ref:
            sketch_ref["record"] = sketch
        fixed = {"condition_id": condition_id, "condition_manifest": condition_ref,
                 "condition_ids": [view["id"] for view in condition["views"]],
                 "mesh_sha256": condition["mesh_sha256"], "sketch": sketch_ref,
                 "hypothesis_id": hypothesis, "support": support, "certificate": proof,
                 "appearance_baseline": dict(BASE_APPEARANCE)}
        if "anchor" in row:
            fixed["anchor"] = row["anchor"]
        names = row.get("surface_names", {})
        targets = ", ".join(f"{edge['body_part']} on {names.get(edge['surface'], edge['surface'])}"
                            for edge in support)
        variants = row.get("variants", [{"scope": "appearance", "change": row.get("change", DEFAULT_CHANGE)}])
        bound_parts = {edge["body_part"] for edge in certificate["contacts"]}
        for i, variant in enumerate(variants, start=1):
            scope, change, text = _prompt_rule(variant)
            axis = next(iter(change))
            if scope == "soft_pose" and axis.endswith("_elbow_flex_deg"):
                side = axis.split("_", 1)[0]
                if bound_parts & {f"{side}_palm", f"{side}_elbow"}:
                    raise ValueError(f"{case_id} cannot change the elbow of a bound arm")
            prompts.append({
                "id": f"{case_id}.{i:02d}", "case_id": case_id, "scope": scope, "fixed": fixed,
                "change": dict(change), "anchor_verified": True, "variant_verified": False,
                "prompt": (f"Use the original CAD and calibrated views. Keep these certified support "
                           f"contacts fixed: {targets}. {text}"),
            })
    result = {"schema_version": 1, "kind": "offline_fixed_support_prompt_manifest",
              "batch": batch_reference, "prompts": prompts, "skipped": skipped}
    if isinstance(document, Mapping) and "provenance" in document:
        result["provenance"] = document["provenance"]
    output.parent.mkdir(parents=True, exist_ok=True)
    _write_json(output, result)
    return result


def _read_cad(path):
    path = Path(path)
    if path.suffix.lower() == ".npz":
        with np.load(path, allow_pickle=False) as archive:
            names = ("vertices", "faces") if "vertices" in archive else ("v", "f")
            return _mesh(archive[names[0]], archive[names[1]])
    if path.suffix.lower() != ".obj":
        raise ValueError("Expected original triangular OBJ or NPZ")
    vertices, faces = [], []
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        fields = line.partition("#")[0].split()
        if not fields:
            continue
        if fields[0] == "v":
            vertices.append([float(value) for value in fields[1:4]])
        if fields[0] == "f":
            if len(fields) != 4:
                raise ValueError("OBJ must already contain original triangles")
            face = [int(item.split("/")[0]) for item in fields[1:]]
            if 0 in face:
                raise ValueError("OBJ vertex indices are nonzero")
            faces.append([i - 1 if i > 0 else len(vertices) + i for i in face])
    return _mesh(vertices, faces)


def _verified_path(value, root, expected):
    path = (root / value).resolve()
    if not path.is_relative_to(root) or _hash(path) != expected:
        raise ValueError(f"Archived event artifact failed its SHA-256 binding: {path}")
    return path


def _edge_identity(contact):
    return contact["body_part"], contact["surface"], contact["role"]


def _native_variants(contacts, include_appearance):
    variations = [
        {"scope": "soft_pose", "change": {"torso_lean_deg": delta}} for delta in (3., -3.)
    ]
    bound = {edge["body_part"] for edge in contacts}
    for side in ("left", "right"):
        if not {f"{side}_palm", f"{side}_elbow"} & bound:
            variations.append({"scope": "soft_pose", "change": {f"{side}_elbow_flex_deg": 5.}})
    if include_appearance:
        variations.append({"scope": "appearance", "change": dict(DEFAULT_CHANGE)})
    return variations


def _accepted_ledger(root, expected):
    path = root / "accepted.jsonl"
    events = [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines()
              if line.strip()]
    if len(events) != expected or len({event["id"] for event in events}) != len(events):
        raise ValueError("Incomplete or duplicated accepted event ledger")
    return events, {"path": path.as_posix(), "sha256": _hash(path)}


def batch_framing_points(batch_dir: Path, mesh_sha256):
    """Fit every accepted native skeleton with extra padding for head and extremities."""
    root = Path(batch_dir).resolve()
    surface, _ = _read_document("surfaces.json", root)
    summary, _ = _read_document("summary.json", root)
    if surface.get("status") != "confirmed" or surface["source_mesh_sha256"] != mesh_sha256:
        raise ValueError("Framing batch references a different original CAD")
    events, accepted_ref = _accepted_ledger(root, summary["accepted_count"])
    if not events:
        raise ValueError("Framing batch has no accepted anchors")
    lower_padding = np.array([.16, .16, .14])
    upper_padding = np.array([.16, .16, .23])
    corner_bits = np.array([[x, y, z] for x in (False, True) for y in (False, True) for z in (False, True)])
    anchors = []
    for event in events:
        joints = np.asarray(event["joints_m"], dtype=float)
        if joints.shape != (55, 3) or not np.isfinite(joints).all():
            raise ValueError(f"Invalid SMPL-X furniture-frame joint array: {event['id']}")
        lower = joints.min(axis=0) - lower_padding
        upper = joints.max(axis=0) + upper_padding
        anchors.append({"id": event["id"], "joints_m": joints,
                        "envelope_corners_m": np.where(corner_bits, upper, lower)})
    points = np.vstack([anchor["envelope_corners_m"] for anchor in anchors])
    return points, {"accepted": accepted_ref, "lower_padding_m": lower_padding.tolist(),
                    "upper_padding_m": upper_padding.tolist(), "anchors": anchors}


def framing_report(condition, framing):
    """Record the per-anchor projection of every joint and fitted enclosure."""
    rows = []
    for anchor in framing["anchors"]:
        views = []
        for view in condition["views"]:
            envelope = projection_bounds(anchor["envelope_corners_m"], view)
            joints = projection_bounds(anchor["joints_m"], view)
            if not (envelope["all_in_frame"] and joints["all_in_frame"]):
                raise ValueError(f"Accepted anchor projection escaped the condition frame: {anchor['id']}")
            views.append({"id": view["id"], "envelope": envelope, "joints": joints})
        rows.append({"id": anchor["id"], "views": views})
    other = {key: value for key, value in framing.items() if key != "anchors"}
    return {**other, "anchor_count": len(rows), "all_in_frame": True, "anchors": rows}


def adapt_batch_receipts(batch_dir: Path, condition_manifest, *, condition_id=None,
                         include_appearance=False, all_accepted=False):
    """Convert a completed native structured batch into verified prompt anchors.

    The source directory contains run_input.json, surfaces.json, proposals.json,
    accepted.jsonl, summary.json, and each accepted event's pose and certificate.
    By default use one anchor per summary cluster. The source OBJ/NPZ, condition
    geometry and confirmed parser geometry must share the same canonical hash.
    """
    root = Path(batch_dir).resolve()
    condition, condition_ref = _condition_record(condition_manifest, Path.cwd())
    metadata, input_ref = _read_document("run_input.json", root)
    surface, surface_ref = _read_document("surfaces.json", root)
    proposals, proposal_ref = _read_document("proposals.json", root)
    summary, summary_ref = _read_document("summary.json", root)
    if (metadata["method"] != "structured" or summary["method"] != "structured"
            or metadata.get("proposal_manifest_sha256") is not None):
        raise ValueError("Expected a geometry-only native structured batch")
    mesh_path = root / metadata["mesh"]
    if _hash(mesh_path) != metadata["mesh_sha256"]:
        raise ValueError("Native batch original CAD file hash changed")
    vertices, faces = _read_cad(mesh_path)
    geometry_hash = sha256(vertices.tobytes() + faces.tobytes()).hexdigest()
    if (surface.get("status") != "confirmed" or surface["source_mesh_sha256"] != geometry_hash
            or condition["mesh_sha256"] != geometry_hash):
        raise ValueError("Batch, parser and conditions must identify the same confirmed original CAD")
    if condition_id is None:
        condition_id = mesh_path.stem
    events, accepted_ref = _accepted_ledger(root, summary["accepted_count"])
    event_by_id = {event["id"]: event for event in events}
    proposal_by_id = {item["id"]: item for item in proposals}
    if len(proposal_by_id) != len(proposals):
        raise ValueError("Duplicated geometry-only proposal IDs")
    representatives = {c["representative_id"]: c["cluster_id"] for c in summary["clusters"]}
    if (len(representatives) != len(summary["clusters"])
            or not representatives.keys() <= event_by_id.keys()):
        raise ValueError("A cluster representative is absent from the accepted event ledger")
    selected = events if all_accepted else [event_by_id[name] for name in representatives]
    surface_names = {patch["id"]: patch["semantic"] for patch in surface.get("patches", [])
                     if patch["semantic"]}
    cases = []
    for event in selected:
        pose = _verified_path(event["pose"], root, event["pose_sha256"])
        proof_path = _verified_path(event["certificate"], root, event["certificate_sha256"])
        proof, _ = _read_document(proof_path, root)
        proposal = proposal_by_id[event["proposal_id"]]
        checks = proof["checks"]
        if (not _passing_certificate(proof) or checks != event["checks"]
                or proposal["sketch"]["source"] != "proposal" or proposal["category"] != event["category"]):
            raise ValueError(f"Invalid accepted or geometry-only proof for {event['id']}")
        contacts = proof["contacts"]
        edge_set = {_edge_identity(contact) for contact in contacts}
        if (len(edge_set) != len(contacts) or len(edge_set) != len(event["contacts"])
                or any(contact.get("status") != "pass" for contact in contacts)
                or edge_set != {_edge_identity(contact) for contact in event["contacts"]}
                or edge_set != {_edge_identity(contact) for contact in proposal["contacts"]}):
            raise ValueError(f"Accepted contacts disagree with geometry-only proposal for {event['id']}")
        for edge in contacts:
            if edge["surface"] != "ground" and edge["surface"] not in surface["regions"]:
                raise ValueError(f"Accepted contact does not resolve to the original finite CAD: {edge['surface']}")
        support = _support_edges(proof)
        event_contacts = {_edge_identity(contact): contact for contact in event["contacts"]}
        if not support:
            raise ValueError(f"Empty support lock for {event['id']}")
        for edge in support:
            points = np.asarray(edge.get("points_m"), dtype=float)
            if (points.ndim != 2 or points.shape[1] != 3 or not len(points) or not np.isfinite(points).all()
                    or edge["points_m"] != event_contacts[_edge_identity(edge)].get("points_m")):
                raise ValueError(f"Exact support points disagree for {event['id']}")
        case_id = f"{condition_id}.{event['id']}"
        sketch = {
            "schema_version": 1, "record_kind": "cad_bound", "interaction_id": case_id,
            "source": "cad_mapper", "frame": "furniture", "units": "m", "asset_sha256": geometry_hash,
            "hypotheses": [{"id": "certified-anchor", "contacts": [
                {"region_id": c["surface"], "body_part": c["body_part"],
                 "role": c["role"], "strength": "required"} for c in contacts
            ]}],
        }
        cases.append({
            "id": case_id, "status": "pass", "geometry_only": True, "condition_id": condition_id,
            "sketch": sketch, "certificate": proof_path.as_posix(), "surface_names": surface_names,
            "variants": _native_variants(contacts, include_appearance),
            "anchor": {"id": event["id"], "category": event["category"],
                       "cluster_id": representatives.get(event["id"]),
                       "proposal_id": proposal["id"], "pose": {"path": pose.as_posix(), "sha256": event["pose_sha256"]}},
        })
    return {
        "cases": cases, "condition_id": condition_id, "conditions": condition_ref,
        "provenance": {"batch_input": input_ref, "parser": surface_ref, "proposals": proposal_ref,
                       "summary": summary_ref, "accepted": accepted_ref},
    }


def main(argv=None):
    parser = ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    render = commands.add_parser("render", help="Render calibrated RGB, metric depth, mask and exterior contour")
    render.add_argument("--mesh", required=True, type=Path)
    render.add_argument("--output", required=True, type=Path)
    render.add_argument("--image-size", type=int, nargs=2, default=(640, 512), metavar=("WIDTH", "HEIGHT"))
    render.add_argument("--depth-png", action="store_true")
    render.add_argument("--frame-batch", type=Path,
                        help="Use an accepted batch's enlarged skeleton bounds for camera fit only")
    prompts = commands.add_parser("prompts", help="Adapt a native structured batch into local inverse prompts")
    prompts.add_argument("--batch", required=True, type=Path)
    prompts.add_argument("--conditions", required=True, type=Path)
    prompts.add_argument("--output", required=True, type=Path)
    prompts.add_argument("--include-appearance", action="store_true")
    prompts.add_argument("--all-accepted", action="store_true")
    args = parser.parse_args(argv)
    if args.command == "render":
        vertices, faces = _read_cad(args.mesh)
        points = framing = None
        if args.frame_batch is not None:
            mesh_sha = sha256(vertices.tobytes() + faces.tobytes()).hexdigest()
            points, framing = batch_framing_points(args.frame_batch, mesh_sha)
        result = render_conditions(vertices, faces, args.output, image_size=args.image_size,
                                   depth_png=args.depth_png, framing_xyz_m=points)
        if framing is not None:
            _write_json(args.output / "framing_report.json", framing_report(result, framing))
        print(f"Wrote {len(result['views'])} calibrated views to {result['manifest_path']}")
    else:
        data = adapt_batch_receipts(args.batch, args.conditions, include_appearance=args.include_appearance,
                                    all_accepted=args.all_accepted)
        result = build_prompt_manifest(data, {data["condition_id"]: args.conditions}, args.output)
        print(f"Wrote {len(result['prompts'])} fixed-support prompts to {args.output}")


if __name__ == "__main__":
    main()
