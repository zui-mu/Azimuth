"""Compare accepted interaction poses on the original CAD in fixed metric views."""

from collections.abc import Mapping
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from math import ceil
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import torch

from .body import ShapeBodyModel, load_shape_pose
from .render_node_b import (
    CAMERAS, COLORS, INK, MUTED, PANEL_SIZE, camera_basis, font, raster, read_mesh, resolve_input,
)


@dataclass(frozen=True)
class _Panel:
    source: dict
    triangles: np.ndarray


def _array(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def _triangles(vertices, faces):
    vertices, faces = _array(vertices), _array(faces)
    if (vertices.ndim != 2 or vertices.shape[1] != 3 or vertices.dtype.kind not in "fiu"
            or not np.isfinite(vertices).all() or faces.ndim != 2 or faces.shape[1] != 3
            or not len(faces) or faces.dtype.kind not in "iu"
            or faces.min() < 0 or faces.max() >= len(vertices)):
        raise ValueError("Expected finite mesh vertices and valid triangular face indices")
    return vertices[faces].astype(np.float64)


def _cad_mesh(cad):
    if isinstance(cad, (str, Path)):
        path = Path(cad)
        payload = path.read_bytes()
        return read_mesh(path, payload), path.stem, sha256(payload).hexdigest(), "file_bytes"
    if isinstance(cad, Mapping):
        v, f = cad["vertices"], cad["faces"]
    elif hasattr(cad, "vertices") and hasattr(cad, "faces"):
        v, f = cad.vertices, cad.faces
    else:
        v, f = cad
    triangles = _triangles(v, f)
    return triangles, "Furniture", _mesh_digest(triangles), "triangle_coordinates"


def _mesh_digest(triangles):
    return sha256(np.asarray(triangles, dtype="<f8").tobytes()).hexdigest()


def _group(rows, *, owners=None):
    if isinstance(rows, Mapping):
        return {str(group): list(entries) for group, entries in rows.items()}
    groups = {}
    for row in rows:
        name = row.get("baseline")
        if name is None:
            if owners is None:
                raise ValueError("A flat candidate record needs a baseline")
            choices = owners.get(row["representative_id"], [])
            if len(choices) != 1:
                raise ValueError(f"Cluster representative needs a baseline: {row['representative_id']!r}")
            name = choices[0]
        groups.setdefault(str(name), []).append(row)
    return groups


def _accepted(row):
    status = str(row.get("status", "")).lower()
    return row.get("accepted") is not False and status not in {"reject", "rejected", "fail", "failed", "invalid"}


def _candidate_mesh(row, body, pose_root, shape_models):
    if "vertices" in row:
        faces = row.get("faces")
        if faces is None:
            if not hasattr(body, "faces"):
                raise ValueError(f"{row['id']}: supply faces or a loaded body for ready vertices")
            faces = body.faces
        return _triangles(row["vertices"], faces), None
    if body is None:
        raise ValueError(f"{row['id']}: pass a fixed-shape SMPL-X body or a licensed model path")
    payload = resolve_input(pose_root, row["pose"]).read_bytes()
    pose, translation, betas = load_shape_pose(BytesIO(payload))
    if isinstance(body, (str, Path)):
        key = tuple(betas)
        if key not in shape_models:
            shape_models[key] = ShapeBodyModel(body, betas)
        model = shape_models[key]
    else:
        model = body
        actual = _array(getattr(model, "betas", np.zeros_like(betas))).reshape(-1)
        if not np.array_equal(betas, actual):
            raise ValueError(f"{row['id']}: pose betas differ from the supplied fixed-shape body")
    with torch.inference_mode():
        kwargs = {"device": model.template.device, "dtype": model.template.dtype}
        vertices, _ = model(torch.as_tensor(pose, **kwargs), torch.as_tensor(translation, **kwargs))
    return _triangles(vertices, model.faces), sha256(payload).hexdigest()


def _prepare(candidates, clusters, body, pose_root):
    groups = _group(candidates)
    by_id = {}
    owners = {}
    for name, rows in groups.items():
        by_id[name] = {}
        for row in rows:
            if not _accepted(row):
                continue
            uid = str(row["id"])
            if uid in by_id[name]:
                raise ValueError(f"Duplicate accepted candidate ID {uid!r} in {name!r}")
            by_id[name][uid] = row
            owners.setdefault(uid, []).append(name)
    representatives = None if clusters is None else _group(clusters, owners=owners)
    if representatives is not None:
        for name in representatives:
            by_id.setdefault(name, {})
    if not by_id:
        by_id["Accepted poses"] = {}
    result, duplicates = {}, {}
    shape_models = {}
    for name, accepted in by_id.items():
        requested = (list(accepted) if representatives is None else
                     [str(row["representative_id"]) for row in representatives.get(name, ())])
        used_ids, used_meshes = set(), set()
        result[name], duplicates[name] = [], []
        for uid in requested:
            if uid not in accepted:
                raise ValueError(f"Cluster representative {uid!r} is absent from accepted {name!r} candidates")
            if uid in used_ids:
                duplicates[name].append(uid)
                continue
            used_ids.add(uid)
            row = accepted[uid]
            triangles, pose_digest = _candidate_mesh(row, body, pose_root, shape_models)
            geometry = _mesh_digest(triangles)
            if representatives is None and geometry in used_meshes:
                duplicates[name].append(uid)
                continue
            used_meshes.add(geometry)
            source = {k: str(row[k]) if row.get(k) is not None else None
                      for k in ("id", "category", "start_id", "proposal_id", "pose")}
            source.update(baseline=name, pose_sha256=pose_digest, geometry_sha256=geometry)
            result[name].append(_Panel(source, triangles))
    return result, {key: len(value) for key, value in by_id.items()}, duplicates


def _frames(cad, groups, views):
    geometry = [cad, *(panel.triangles for group in groups.values() for panel in group)]
    frames, spans = {}, []
    for view in views:
        basis = camera_basis(view)
        xy = [mesh.reshape(-1, 3) @ basis[:, :2] for mesh in geometry]
        low = np.min([p.min(axis=0) for p in xy], axis=0)
        high = np.max([p.max(axis=0) for p in xy], axis=0)
        frames[view] = basis, (low + high) / 2
        spans.append(high - low)
    span = np.maximum(np.maximum.reduce(spans), 1e-8)
    scale = float(np.min((np.asarray(PANEL_SIZE) - 36) / span))
    return {view: (*frames[view], scale) for view in views}


def _wrap(text, draw, style, width):
    """Wrap by actual font width, including identifiers without spaces."""
    text = " ".join(str(text).split())
    lines = []
    while text and draw.textlength(text, font=style) > width:
        end = 1
        while end < len(text) and draw.textlength(text[:end + 1], font=style) <= width:
            end += 1
        word = text.rfind(" ", 0, end + 1)
        if word > end // 2:
            end = word
        lines.append(text[:end])
        text = text[end:].lstrip()
    return [*lines, text] if text else lines


def _labels(panel, draw, width, large, small, *, has_other_pages):
    if panel is None:
        message = "No additional poses on this page" if has_other_pages else "No distinct accepted poses"
        return [(message, large, 30)]
    source = panel.source
    entries = ((source["category"] or "Accepted pose", large, 27),
               (f"ID  {source['id']}", small, 20),
               (f"Start  {source['start_id'] or '—'}   ·   Proposal  {source['proposal_id'] or '—'}", small, 20))
    return [(line, style, line_height) for text, style, line_height in entries
            for line in _wrap(text, draw, style, width)]


def _page(path, name, cad, page_groups, counts, frames, index, page_count):
    w, h = PANEL_SIZE
    gap, margin, column_gap = 8, 24, 24
    group_width = len(frames) * w + (len(frames) - 1) * gap
    width = 2 * margin + len(page_groups) * group_width + (len(page_groups) - 1) * column_gap
    title, group_style, category, info = font(32, True), font(21, True), font(19, True), font(15)
    draw = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    heading = _wrap(name, draw, title, width - 2 * margin)
    group_headings = {}
    for group in page_groups:
        group_headings[group] = _wrap(group, draw, group_style, group_width - 25)
    header = 30 + 42 * len(heading) + 35
    group_height = 50 + 28 * max(map(len, group_headings.values()))
    count = max(1, max(map(len, page_groups.values())))
    empty = np.empty((0, 3, 3), dtype=float)
    bands = []
    for row in range(count):
        items = {}
        for group, panels in page_groups.items():
            panel = panels[row] if row < len(panels) else None
            labels = (_labels(panel, draw, group_width - 20, category, info, has_other_pages=counts[group] > 0)
                      if panel is not None or row == 0 else [])
            items[group] = panel, labels
        height = max(sum(line[2] for line in labels) for _, labels in items.values()) + 32
        bands.append((items, height))
    image = Image.new("RGB", (width, header + group_height + sum(h + m + 15 for _, m in bands) + margin), "white")
    draw = ImageDraw.Draw(image)
    for j, line in enumerate(heading):
        draw.text((margin, 16 + j * 42), line, fill=INK, font=title)
    scale = next(iter(frames.values()))[2]
    draw.text((margin, header - 37),
              f"Orthographic views   ·   {scale:.1f} px/m   ·   Page {index}/{page_count}", fill=MUTED, font=info)
    for i, group in enumerate(page_groups):
        x = margin + i * (group_width + column_gap)
        tone = tuple(round(c * 255) for c in COLORS[i % len(COLORS)])
        draw.rectangle((x, header, x + group_width, header + group_height - 12), fill="#eef3f5")
        draw.rectangle((x, header, x + 5, header + group_height - 12), fill=tone)
        for j, line in enumerate(group_headings[group]):
            draw.text((x + 15, header + 8 + 28 * j), line, fill=INK, font=group_style)
        draw.text((x + 15, header + group_height - 36),
                  f"{counts[group]} distinct accepted", fill=MUTED, font=info)
    y = header + group_height
    for items, info_height in bands:
        for i, (group, (panel, labels)) in enumerate(items.items()):
            if not labels:
                continue
            x = margin + i * (group_width + column_gap)
            offset = y
            for line, style, line_height in labels:
                draw.text((x + 5, offset), line, fill=INK, font=style)
                offset += line_height
            color = COLORS[i % len(COLORS)]
            for j, (view, frame) in enumerate(frames.items()):
                left = x + j * (w + gap)
                top = y + info_height
                draw.text((left + 5, top - 23), view.title(), fill=MUTED, font=info)
                part = panel.triangles if panel else empty
                image.paste(raster(part, cad, frame, [], color), (left, top))
        y += h + info_height + 15
    pending = path.with_name(f".{path.name}.pending")
    image.save(pending, format="PNG")
    pending.replace(path)


def render_contact_sheet(
    output, raw_cad, candidates, *, clusters=None, pose_root=None, body=None, furniture_name=None,
    views=("oblique", "side"), rows_per_page=3,
):
    """Write PNG pages for one raw CAD and return a JSON-serializable rendering receipt.

    Pass accepted records as {baseline: [records]} or as a flat iterable with a
    baseline on each record. A record uses id, category, start_id, proposal_id and
    either a relative pose NPZ or ready vertices/faces. If supplied, clusters
    select representative_id in the same grouped or flat format. The declared
    ordering is preserved. Declared clusters remain authoritative; exact duplicate
    meshes within a baseline are omitted only when clusters are not supplied.

    raw_cad accepts a triangulated OBJ/NPZ path, (vertices, faces), a mapping with
    those arrays, or an OriginalMesh. All mesh coordinates are furniture metres.
    pose_root defaults to the output directory. body is a fixed-shape model or the
    licensed model path, and is required only for an NPZ pose or missing body faces.
    Extra pages use the requested PNG stem plus -02, -03, etc. All candidates and
    both baselines share one scale and one camera per view across all pages.
    """
    output = Path(output).resolve()
    if output.suffix.lower() != ".png":
        raise ValueError("Contact sheet output must be a PNG path")
    views = tuple(views)
    if not views or len(views) != len(set(views)) or any(view not in CAMERAS for view in views):
        raise ValueError(f"Choose unique views from {tuple(CAMERAS)}")
    if type(rows_per_page) is not int or rows_per_page < 1:
        raise ValueError("rows_per_page must be a positive integer")
    pose_root = Path(pose_root).resolve() if pose_root is not None else output.parent
    cad, default_name, cad_sha, hash_input = _cad_mesh(raw_cad)
    groups, accepted, duplicates = _prepare(candidates, clusters, body, pose_root)
    frames = _frames(cad, groups, views)
    name = str(furniture_name or default_name)
    counts = {key: len(panels) for key, panels in groups.items()}
    page_count = max(1, ceil(max(counts.values()) / rows_per_page))
    output.parent.mkdir(parents=True, exist_ok=True)
    pages = []
    for i in range(page_count):
        start = i * rows_per_page
        batch = {key: panels[start:start + rows_per_page] for key, panels in groups.items()}
        path = output if i == 0 else output.with_name(f"{output.stem}-{i+1:02d}{output.suffix}")
        _page(path, name, cad, batch, counts, frames, i+1, page_count)
        displayed = [panels[row].source for row in range(rows_per_page) for panels in batch.values() if row < len(panels)]
        pages.append(dict(path=str(path), sha256=sha256(path.read_bytes()).hexdigest(), candidates=displayed))
    return dict(furniture=name, cad_sha256=cad_sha, cad_hash_input=hash_input, views=list(views),
                accepted_counts=accepted, representative_counts=counts, duplicates=duplicates, pages=pages,
                frames={view: dict(basis=basis.tolist(), center_m=center.tolist(), pixels_per_meter=scale)
                        for view, (basis, center, scale) in frames.items()})
