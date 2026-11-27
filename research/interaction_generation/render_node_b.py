"""Render fixed-camera Node B reviews from saved poses and frozen original CAD.

The orthographic z-buffer follows Node A's read-only render_review.py.
No search or acceptance code is used by the renderer.
"""
from argparse import ArgumentParser
from collections import defaultdict
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import re
from textwrap import wrap

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

from .body import ShapeBodyModel, load_shape_pose


CAMERAS = {"front": (0., 1., .06), "oblique": (.55, .80, .28), "side": (1., 0., .08)}
PANEL_SIZE = (394, 342)
ROWS_PER_PAGE = 5
REVIEW_FIELDS = {
    "free_arm_posture": "Check wrist and free-arm hang, clearance and relaxed posture.",
    "shoulders_elbows": "Check shoulder elevation, elbow flexion and left-right coordination.",
    "torso_lean": "Check forward lean in the side view and lateral tilt in the front view.",
    "palm_foot_contact_vs_legs": "Check visible palm/foot support and clearance from the furniture legs.",
}
COLORS = ((.27, .59, .75), (.31, .65, .47), (.47, .49, .78), (.57, .54, .34))
DIAGNOSTIC_COLOR = (.76, .43, .30)
INK = "#172d37"
MUTED = "#49636f"


@dataclass
class Candidate:
    row: dict
    number: int | None
    pose: str
    status: str
    body: np.ndarray
    marked_faces: list[int]
    digest: str
    exact_status: str | None
    features: dict | None

    @property
    def label(self):
        return "FAILED BEST" if self.number is None else f"CANDIDATE {self.number}"

    @property
    def color(self):
        return DIAGNOSTIC_COLOR if self.number is None else COLORS[(self.number - 1) % len(COLORS)]


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def resolve_input(root, name):
    rel = Path(name)
    if rel.is_absolute():
        raise ValueError(f"Expected a relative artifact path, got {name!r}")
    path = (root / rel).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f"Artifact path escapes its input directory: {name!r}")
    return path


def read_mesh(path, payload):
    if path.suffix.lower() == ".obj":
        vertices, faces = [], []
        for line in payload.decode("utf-8-sig").splitlines():
            tokens = line.partition("#")[0].split()
            if not tokens:
                continue
            if tokens[0] == "v":
                vertices.append([float(value) for value in tokens[1:4]])
            elif tokens[0] == "f":
                if len(tokens) != 4:
                    raise ValueError(f"{path}: CAD faces must already be triangulated")
                indices = [int(token.partition("/")[0]) for token in tokens[1:]]
                if 0 in indices:
                    raise ValueError(f"{path}: OBJ indices are one-based")
                faces.append([i - 1 if i > 0 else len(vertices) + i for i in indices])
        vertices, faces = np.asarray(vertices, dtype=float), np.asarray(faces, dtype=np.int64)
    elif path.suffix.lower() == ".npz":
        with np.load(BytesIO(payload), allow_pickle=False) as archive:
            names = ("vertices", "faces") if "vertices" in archive else ("v", "f")
            vertices = np.asarray(archive[names[0]], dtype=float)
            faces = np.asarray(archive[names[1]])
    else:
        raise ValueError(f"{path}: expected a triangulated OBJ or mesh NPZ")
    if (vertices.ndim != 2 or vertices.shape[1] != 3 or not np.isfinite(vertices).all()
            or faces.ndim != 2 or faces.shape[1] != 3 or not len(faces)
            or not np.issubdtype(faces.dtype, np.integer) or faces.min() < 0 or faces.max() >= len(vertices)):
        raise ValueError(f"{path}: invalid Cartesian vertices or triangle indices")
    return vertices[faces]


def adapt_node_a(results, inputs):
    """Convert Node A's paired receipts to Node B's review contract in memory."""
    fixtures = {row["id"]: row for row in inputs["fixtures"]}
    rows = []
    for result in results["rows"]:
        fixture = fixtures[result["id"]]
        entry = dict(id=fixture["id"], family=fixture["family"], group=fixture["fixture"],
                     shape="shaped" if any(fixture["betas"]) else "neutral",
                     status=result["status"], asset=fixture["family"], solutions=[])
        pose = dict(pose=fixture["pose"], acceptance=result)
        if result["status"] == "pass":
            entry["solutions"] = [pose]
        else:
            entry["diagnostic_pose"] = pose
        rows.append(entry)
    return {"rows": rows, "assets": inputs["cad"]}


def file_asset(root, ref, catalog):
    item = catalog.get(ref, ref) if isinstance(ref, str) else ref
    if isinstance(item, dict):
        spec = item.get("file", item.get("path"))
        expected = item.get("file_sha256")
    else:
        spec, expected = item, None
    if not isinstance(spec, str) or not spec:
        raise ValueError(f"Invalid CAD asset reference {ref!r}")
    path = resolve_input(root, spec)
    if not path.is_file() and not path.suffix:
        possible = [p for p in (path.with_suffix(".obj"), path.with_suffix(".npz")) if p.is_file()]
        if len(possible) == 1:
            path = resolve_input(root, possible[0].relative_to(root))
    if not path.is_file():
        raise FileNotFoundError(f"Missing CAD asset: {path}")
    return path, expected


def pose_specs(row):
    for index, solution in enumerate(row["solutions"], 1):
        yield index, solution
    diagnostic = row.get("diagnostic_pose")
    if diagnostic:
        details = {"pose": diagnostic} if isinstance(diagnostic, str) else diagnostic
        yield None, {"status": "rejected", "independent": row.get("diagnostic_independent"),
                     "features": row.get("diagnostic_features")} | details


def highlighted_faces(evidence, n_faces):
    cad, body = evidence.get("cad") or {}, evidence.get("self_intersection") or {}
    faces = {int(pair[0]) for pair in cad.get("surface_pairs", [])}
    faces.update(int(face) for pair in body.get("new_pairs", []) for face in pair)
    if any(not 0 <= face < n_faces for face in faces):
        raise ValueError("Recorded intersection face is outside the pose topology")
    return sorted(faces)


def frozen_digests(root):
    path = root / "fixtures.json"
    if not path.is_file():
        return {}
    manifest = read_json(path)
    rows = manifest["rows"] if isinstance(manifest, dict) else manifest
    digests = {}
    for row in rows:
        if "asset" in row and "sha256" in row:
            asset = resolve_input(root, row["asset"])
            digest = row["sha256"]
            if digests.setdefault(asset, digest) != digest:
                raise ValueError(f"Conflicting frozen CAD hashes for {asset}")
    return digests


def prepare(manifest, result_root, asset_root, model_path):
    rows = manifest["rows"]
    if len({row["id"] for row in rows}) != len(rows):
        raise ValueError("Duplicate result row ID")
    catalog = manifest.get("assets", manifest.get("cad", {}))
    models, assets, poses = {}, {}, {}
    frozen = frozen_digests(asset_root)
    groups = defaultdict(list)
    missing = []
    for row in rows:
        path, expected = file_asset(asset_root, row["asset"], catalog)
        key = path.relative_to(asset_root).as_posix()
        if key not in assets:
            raw = path.read_bytes()
            assets[key] = dict(triangles=read_mesh(path, raw), sha256=sha256(raw).hexdigest())
        if any(digest and digest != assets[key]["sha256"] for digest in (expected, frozen.get(path))):
            raise ValueError(f"CAD file SHA-256 mismatch: {path}")
        specs = list(pose_specs(row))
        if not specs:
            missing.append({k: row[k] for k in ("id", "family", "shape", "group", "status")} | {"asset": key})
        for number, spec in specs:
            pose = spec["pose"]
            source = resolve_input(result_root, pose)
            if source not in poses:
                payload = source.read_bytes()
                q, t, beta = load_shape_pose(BytesIO(payload))
                fixed_shape = tuple(beta)
                if fixed_shape not in models:
                    models[fixed_shape] = ShapeBodyModel(model_path, beta)
                model = models[fixed_shape]
                with torch.inference_mode():
                    vertices, _ = model(torch.from_numpy(q), torch.from_numpy(t))
                poses[source] = vertices.numpy()[model.faces], sha256(payload).hexdigest()
            body, digest = poses[source]
            if spec.get("sha256") not in (None, digest):
                raise ValueError(f"Pose file SHA-256 mismatch: {source}")
            evidence = spec.get("independent") or spec.get("acceptance") or spec.get("verification") or spec
            status = spec.get("status", evidence.get("status", row["status"]))
            groups[row["family"], key].append(
                Candidate(row, number, pose, str(status), body, highlighted_faces(evidence, len(body)), digest,
                          evidence.get("status") if evidence is not spec else None, spec.get("features")))
    return groups, assets, missing


def camera_basis(name):
    direction = np.asarray(CAMERAS[name], dtype=float)
    direction /= np.linalg.norm(direction)
    right = np.cross([0., 0., 1.], direction)
    right /= np.linalg.norm(right)
    return np.column_stack((right, np.cross(direction, right), direction))


def family_frames(groups, assets, views):
    """Share one metric pixel scale across all views, assets and shapes in a family."""
    geometry = defaultdict(list)
    for (family, asset), candidates in groups.items():
        geometry[family].extend([assets[asset]["triangles"], *(item.body for item in candidates)])
    out = {}
    for family, parts in geometry.items():
        limits = {}
        for name in views:
            basis = camera_basis(name)
            lows, highs = [], []
            for triangles in parts:
                xy = triangles.reshape(-1, 3) @ basis[:, :2]
                lows.append(xy.min(axis=0))
                highs.append(xy.max(axis=0))
            low, high = np.min(lows, axis=0), np.max(highs, axis=0)
            limits[name] = (basis, (low + high) / 2, high - low)
        span = np.maximum.reduce([item[2] for item in limits.values()])
        scale = min((np.asarray(PANEL_SIZE) - 34) / np.maximum(span, 1e-8))
        out[family] = {name: (basis, center, float(scale)) for name, (basis, center, _) in limits.items()}
    return out


def raster(body, cad, frame, highlights, body_color):
    """Shade and depth-test the supplied original triangles."""
    basis, center, scale = frame
    triangles = np.concatenate((body, cad))
    normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
    intensity = .60 + .40 * np.clip(normals @ np.array([-.42, .65, .63]), 0., 1.)
    colors = np.tile([.75, .66, .53], (len(triangles), 1))
    colors[:len(body)] = body_color
    colors[highlights] = [.90, .24, .18]
    projected = triangles @ basis
    projected[:, :, :2] = (projected[:, :, :2] - center) * scale + np.asarray(PANEL_SIZE) / 2
    tints = np.rint(colors * intensity[:, None] * 255).astype(np.uint8)
    width, height = PANEL_SIZE
    rgb = np.empty((height, width, 3), dtype=np.uint8)
    rgb[:] = (247, 249, 250)
    depth = np.full((height, width), -np.inf)
    low = np.maximum(np.floor(projected[:, :, :2].min(axis=1)).astype(int), 0)
    high = np.minimum(np.ceil(projected[:, :, :2].max(axis=1)).astype(int), (width, height))
    live = np.flatnonzero(np.all(high > low, axis=1))
    for index in live:
        px, py = low[index]
        qx, qy = high[index]
        origin, second, third = projected[index]
        dx1, dy1, dz1 = second - origin
        dx2, dy2, dz2 = third - origin
        determinant = dx1 * dy2 - dx2 * dy1
        if abs(determinant) < 1e-8:
            continue
        x = np.arange(px, qx)[None, :] + .5 - origin[0]
        y = np.arange(py, qy)[:, None] + .5 - origin[1]
        u = (x * dy2 - y * dx2) / determinant
        v = (y * dx1 - x * dy1) / determinant
        candidate_depth = origin[2] + u * dz1 + v * dz2
        patch = depth[py:qy, px:qx]
        visible = (u >= -1e-6) & (v >= -1e-6) & (u + v <= 1.000001) & (candidate_depth > patch)
        patch[visible] = candidate_depth[visible]
        rgb[py:qy, px:qx][visible] = tints[index]
    return Image.fromarray(rgb[::-1].copy())


def font(size, bold=False):
    file = "msyhbd.ttc" if bold else "msyh.ttc"
    windows = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts" / file
    if windows.is_file():
        return ImageFont.truetype(str(windows), size)
    return ImageFont.load_default(size=size)


def render_page(path, family, asset, asset_sha, cad, candidates, frames, page, page_count):
    width, height = PANEL_SIZE
    left, margin, gap, head, step = 238, 24, 9, 135, height + 10
    image = Image.new("RGB", (left + (width + gap) * len(frames) + margin,
                              head + len(candidates) * step + margin), "white")
    draw = ImageDraw.Draw(image)
    title, heading, body, small = font(31, True), font(18, True), font(16), font(13)
    draw.text((margin, 18), f"Azimuth | {family}", font=title, fill=INK)
    asset_name = wrap(asset, width=95, max_lines=1, placeholder="…")[0]
    draw.text((margin, 61), f"{asset_name}  |  SHA-256 {asset_sha[:12]}  |  Page {page}/{page_count}",
              font=body, fill=MUTED)
    scale = next(iter(frames.values()))[2]
    draw.text((margin, 89), f"ORTHOGRAPHIC   {scale:.1f} px/m   ·   Red = recorded intersecting body triangles",
              font=small, fill=MUTED)
    for col, view in enumerate(frames):
        draw.text((left + col * (width + gap), 113), view.upper(), font=small, fill=INK)
    for index, item in enumerate(candidates):
        y = head + index * step
        tone = tuple(round(x * 255) for x in item.color)
        draw.rounded_rectangle((margin, y + 5, left - 13, y + height - 5), radius=8, fill="#f4f6f7")
        draw.rectangle((margin + 1, y + 12, margin + 5, y + 137), fill=tone)
        x = margin + 15
        draw.text((x, y + 17), item.label, font=heading, fill=INK)
        draw.text((x, y + 46), item.status.upper(), font=small, fill=MUTED)
        labels = [item.row["id"], f"Group: {item.row['group']}", f"Shape: {item.row['shape']}"]
        baseline = y + 74
        for label in labels:
            lines = wrap(str(label), width=20, break_long_words=True, max_lines=4, placeholder="…")
            draw.multiline_text((x, baseline), "\n".join(lines), font=body, fill=INK, spacing=3)
            baseline += 21 * len(lines) + 8
        for col, frame in enumerate(frames.values()):
            image.paste(raster(item.body, cad, frame, item.marked_faces, item.color), (left + col * (width + gap), y))
        bar_px = round(min(.25, .5 * width / scale) * scale)
        bar_x = left + 9
        bar_y = y + height - 10
        draw.line((bar_x, bar_y, bar_x + bar_px, bar_y), fill=INK, width=2)
        draw.text((bar_x + bar_px + 5, bar_y - 8), f"{bar_px / scale:.2f} m", font=small, fill=INK)
    image.save(path)


def ordered_runs(candidates):
    by_group = defaultdict(list)
    for item in candidates:
        by_group[item.row["group"]].append(item)
    for _, run in sorted(by_group.items(),
                             key=lambda pair: (all(item.number is None for item in pair[1]), str(pair[0]))):
        yield sorted(run, key=lambda item: (str(item.row["shape"]), str(item.row["id"]),
                                           item.number is None, item.number or 0))


def paginate(candidates):
    page = []
    for run in ordered_runs(candidates):
        if page and len(page) + len(run) > ROWS_PER_PAGE:
            yield page
            page = []
        page.extend(run)
    if page:
        yield page


def build_review(output, groups, assets, missing, views, manifest_path):
    frames = family_frames(groups, assets, views)
    boards = []
    lines = ["# Azimuth Node B visual review", "",
             "Family pages share a fixed metric scale and view framing. Each board uses one frozen CAD file.", "",
             "## Review checklist", ""]
    lines.extend(f"- **{field.replace('_', ' ').capitalize()}** — {prompt}"
                 for field, prompt in REVIEW_FIELDS.items())
    lines.extend(("", "## Same-CAD comparisons", ""))
    for index, ((family, key), candidates) in enumerate(sorted(groups.items()), 1):
        asset = assets[key]
        slug = re.sub(r"[^a-z0-9-]+", "-", str(family).lower()).strip("-")[:40] or "family"
        pages = list(paginate(candidates))
        for number, page in enumerate(pages, 1):
            name = f"{index:02d}-{slug}-{number:02d}.png"
            render_page(output / name, family, key, asset["sha256"], asset["triangles"], page,
                        frames[family], number, len(pages))
            boards.append(dict(file=name, family=family, asset=key, asset_sha256=asset["sha256"],
                               candidates=[dict(
                                   id=c.row["id"], shape=c.row["shape"], group=c.row["group"], row_status=c.row["status"],
                                   pose=c.pose, pose_sha256=c.digest, candidate=c.number, status=c.status,
                                   kind="failed_best" if c.number is None else "solution",
                                   highlighted_face_count=len(c.marked_faces), independent_status=c.exact_status,
                                   recorded_features=c.features, review=dict.fromkeys(REVIEW_FIELDS),
                               ) for c in page]))
            lines.extend((f"### {family} · {key} · {number}/{len(pages)}", "",
                          f"![{family} fixed-camera comparisons]({name})", "",
                          "| Case | Group | Shape | Pose | Status |",
                          "| --- | --- | --- | --- | --- |"))
            for item in page:
                columns = [item.row["id"], item.row["group"], item.row["shape"], item.label, item.status]
                lines.append("| " + " | ".join(str(cell).replace("|", r"\|").replace("\n", " ")
                                                 for cell in columns) + " |")
            lines.append("")
    if missing:
        lines.extend(("## Cases without a recorded pose", "",
                      *(f"- {row['id']} · {row['group']} · {row['status']}" for row in missing), ""))
    receipt = dict(source_manifest=str(manifest_path), visual_review="pending", review_fields=REVIEW_FIELDS,
                   views=list(views), family_frames={family: {
                       view: dict(basis=basis.tolist(), center_m=center.tolist(), pixels_per_meter=scale)
                       for view, (basis, center, scale) in cameras.items()
                   } for family, cameras in frames.items()}, boards=boards, unavailable=missing)
    (output / "review.json").write_text(json.dumps(receipt, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                                        encoding="utf-8")
    (output / "review.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return receipt


def main(argv=None):
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True, help="Runner results.json or its directory")
    parser.add_argument("--assets", type=Path, required=True, help="Frozen triangular CAD directory")
    parser.add_argument("--output", type=Path, required=True, help="New directory for review images and receipts")
    parser.add_argument("--model", type=Path, default=os.environ.get("AZIMUTH_SMPLX_PATH"))
    parser.add_argument("--views", nargs="+", choices=tuple(CAMERAS), default=list(CAMERAS))
    parser.add_argument("--node-a-inputs", type=Path, help="Read-only adapter for Node A's inputs.json")
    args = parser.parse_args(argv)
    if len(args.views) not in (2, 3) or len(set(args.views)) != len(args.views):
        parser.error("select two or three distinct views")
    if args.model is None or not args.model.is_absolute():
        parser.error("provide the absolute SMPL-X path in AZIMUTH_SMPLX_PATH or --model")
    results = args.results.resolve()
    if results.is_dir():
        results = results / "results.json"
    asset_root, output = args.assets.resolve(), args.output.resolve()
    if output.is_relative_to(asset_root):
        parser.error("choose an output directory outside the frozen CAD directory")
    manifest = read_json(results)
    if args.node_a_inputs:
        manifest = adapt_node_a(manifest, read_json(args.node_a_inputs))
    torch.set_num_threads(1)
    groups, assets, missing = prepare(manifest, results.parent, asset_root, args.model)
    output.mkdir(parents=True, exist_ok=False)
    receipt = build_review(output, groups, assets, missing, args.views, results)
    print(f"Node B review: {len(receipt['boards'])} boards, {len(missing)} cases without a pose; {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
