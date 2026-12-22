"""Project real inputs, detected keypoints, skeletons and mesh contours for display."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .prediction.unified._core.triangulation import local_cameras, projection

# Anatomical left/right identity is explicit; image left/right is never inferred from pixels.
LEFT_JOINTS = {1, 4, 7, 10, 16, 18, 20}
RIGHT_JOINTS = {2, 5, 8, 11, 17, 19, 21}
SKELETON_EDGES = (
    (0, 1), (0, 2), (0, 15), (15, 16), (15, 17), (1, 4), (2, 5),
    (4, 7), (5, 8), (7, 10), (8, 11), (16, 18), (17, 19), (18, 20), (19, 21),
)
COLORS_BGR = {
    "left": (255, 220, 0),     # cyan: anatomical left
    "right": (0, 170, 255),    # orange: anatomical right
    "center": (255, 255, 255),
    "keypoint": (0, 255, 0),
    "mesh_v1": (255, 220, 0),
    "mesh_refined": (0, 255, 120),
}


def project_furniture_points(points, camera):
    """Project furniture-frame points through a furniture-local registered camera."""
    result = []
    xyz = np.asarray(points, dtype=float).reshape(-1, 3)
    for point in xyz:
        record = projection(camera, point)
        result.append(np.asarray(record[0], dtype=float) if record is not None else None)
    return result


def _load_rgb(path):
    with Image.open(path) as image:
        rgb = np.asarray(image.convert("RGB"))
    return rgb


def _save_rgb(path, array):
    Image.fromarray(array).save(path)


MAIN_BODY_JOINTS = set(range(22))
LEFT_HAND_JOINTS = set(range(25, 40))
RIGHT_HAND_JOINTS = set(range(40, 55))
FACE_JOINTS = {22, 23, 24}


def _top_banner(canvas, text):
    height, width = canvas.shape[:2]
    bar = canvas.copy()
    cv2.rectangle(bar, (0, 0), (width, 34), (20, 24, 30), -1)
    canvas[:] = cv2.addWeighted(bar, 0.78, canvas, 0.22, 0)
    cv2.putText(canvas, text, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.52,
                (245, 245, 245), 1, cv2.LINE_AA)
    return canvas


def _joint_color(joint_index, point_joint=False):
    if point_joint:
        return COLORS_BGR["keypoint"]
    if joint_index in LEFT_JOINTS or joint_index in LEFT_HAND_JOINTS:
        return COLORS_BGR["left"]
    if joint_index in RIGHT_JOINTS or joint_index in RIGHT_HAND_JOINTS:
        return COLORS_BGR["right"]
    return COLORS_BGR["center"]


def _draw_skeleton(bgr, joints, camera, title):
    canvas = bgr.copy()
    xyz = np.asarray(joints, dtype=float)
    projected = project_furniture_points(xyz, camera)
    for a, b in SKELETON_EDGES:
        if a >= len(projected) or b >= len(projected):
            continue
        pa, pb = projected[a], projected[b]
        if pa is None or pb is None or not (np.isfinite(pa).all() and np.isfinite(pb).all()):
            continue
        side = a if a in LEFT_JOINTS | RIGHT_JOINTS else b
        color = COLORS_BGR["left"] if side in LEFT_JOINTS else (
            COLORS_BGR["right"] if side in RIGHT_JOINTS else COLORS_BGR["center"])
        cv2.line(canvas, tuple(np.round(pa).astype(int)), tuple(np.round(pb).astype(int)), color, 2, cv2.LINE_AA)
    for index, point in enumerate(projected):
        if point is None or not np.isfinite(point).all():
            continue
        if not (0 <= point[0] < canvas.shape[1] and 0 <= point[1] < canvas.shape[0]):
            continue
        if index in MAIN_BODY_JOINTS:
            radius = 4
            thickness = -1
        elif index in LEFT_HAND_JOINTS | RIGHT_HAND_JOINTS:
            radius = 1
            thickness = -1
        elif index in FACE_JOINTS:
            radius = 1
            thickness = 1
        else:
            radius = 1
            thickness = -1
        cv2.circle(canvas, tuple(np.round(point).astype(int)), radius, _joint_color(index), thickness, cv2.LINE_AA)
    _top_banner(canvas, f"{title} | L=cyan  R=orange  main=thick  fingers=small")
    return canvas, projected


def _draw_keypoints(bgr, observation, camera):
    canvas = bgr.copy()
    counts = {"valid": 0, "missing": 0, "outside": 0}
    for name, point in observation["points"].items():
        pixel = point.get("pixel")
        if point.get("valid") and pixel is not None:
            x, y = float(pixel[0]), float(pixel[1])
            if 0 <= x < canvas.shape[1] and 0 <= y < canvas.shape[0]:
                color = COLORS_BGR["left"] if name.startswith("left") else (
                    COLORS_BGR["right"] if name.startswith("right") else COLORS_BGR["keypoint"])
                cv2.circle(canvas, (int(round(x)), int(round(y))), 4, color, -1, cv2.LINE_AA)
                counts["valid"] += 1
            else:
                counts["outside"] += 1
        else:
            counts["missing"] += 1
    _top_banner(canvas, f"Detected keypoints: {counts['valid']} valid, {counts['missing']} missing")
    return canvas, counts


def _clip_camera_triangle(points_cam, near=0.05):
    """Clip one camera-space polygon against z >= near; return projected 2D polygon."""
    polygon = [np.asarray(point, dtype=float) for point in points_cam]
    clipped = []
    for index, current in enumerate(polygon):
        previous = polygon[index - 1]
        current_in = current[2] >= near
        previous_in = previous[2] >= near
        if current_in != previous_in:
            fraction = (near - previous[2]) / (current[2] - previous[2])
            clipped.append(previous + fraction * (current - previous))
        if current_in:
            clipped.append(current)
    return clipped


def rasterize_mesh(vertices, faces, camera, width, height, near=0.05):
    """CPU triangle rasterization with a true z-buffer; returns silhouette mask, depth, stats."""
    vertices = np.asarray(vertices, dtype=float)
    faces = np.asarray(faces, dtype=np.int64)
    K = np.asarray(camera["K"], dtype=float)
    R = np.asarray(camera["R"], dtype=float)
    t = np.asarray(camera["t"], dtype=float)
    depth = np.full((height, width), np.inf, dtype=np.float32)
    drawable = 0
    clipped = 0
    invalid = 0
    for face in faces:
        tri = vertices[face]
        if tri.shape != (3, 3) or not np.isfinite(tri).all():
            invalid += 1
            continue
        cam = tri @ R.T + t
        if np.all(cam[:, 2] < near):
            invalid += 1
            continue
        if np.any(cam[:, 2] < near):
            clipped += 1
        polygon = _clip_camera_triangle(cam, near)
        if len(polygon) < 3:
            invalid += 1
            continue
        projected = []
        for point in polygon:
            p = K @ point
            if abs(p[2]) < 1e-12:
                projected = []
                break
            projected.append((p[0] / p[2], p[1] / p[2], point[2]))
        if len(projected) < 3:
            invalid += 1
            continue
        # Fan triangulation after near-plane clip.
        for i in range(1, len(projected) - 1):
            a, b, c = projected[0], projected[i], projected[i + 1]
            xmin = max(0, int(np.floor(min(a[0], b[0], c[0]))))
            xmax = min(width - 1, int(np.ceil(max(a[0], b[0], c[0]))))
            ymin = max(0, int(np.floor(min(a[1], b[1], c[1]))))
            ymax = min(height - 1, int(np.ceil(max(a[1], b[1], c[1]))))
            if xmax < xmin or ymax < ymin:
                continue
            denom = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1])
            if abs(denom) < 1e-10:
                continue
            xs = np.arange(xmin, xmax + 1, dtype=float) + 0.5
            ys = np.arange(ymin, ymax + 1, dtype=float) + 0.5
            xx, yy = np.meshgrid(xs, ys)
            wa = ((b[1] - c[1]) * (xx - c[0]) + (c[0] - b[0]) * (yy - c[1])) / denom
            wb = ((c[1] - a[1]) * (xx - c[0]) + (a[0] - c[0]) * (yy - c[1])) / denom
            wc = 1.0 - wa - wb
            inside = (wa >= -1e-6) & (wb >= -1e-6) & (wc >= -1e-6)
            if not inside.any():
                continue
            zz = (wa * a[2] + wb * b[2] + wc * c[2]).astype(np.float32)
            sub = depth[ymin:ymax + 1, xmin:xmax + 1]
            update = inside & (zz < sub)
            if update.any():
                sub[update] = zz[update]
                drawable += 1
    mask = np.isfinite(depth)
    return mask, depth, {"triangles_total": int(len(faces)), "raster_updates": drawable,
                         "near_clipped_triangles": clipped, "invalid_triangles": invalid}


def _draw_mesh(bgr, vertices, faces, camera, title, color):
    canvas = bgr.copy()
    height, width = canvas.shape[:2]
    mask, depth, stats = rasterize_mesh(vertices, faces, camera, width, height)
    if mask.any():
        z = depth[mask]
        low, high = float(z.min()), float(z.max())
        depth_safe = np.where(mask, depth, high)
        shade = (1.0 - 0.45 * (depth_safe - low) / max(high - low, 1e-6))
        overlay = canvas.astype(np.float32)
        target = np.asarray(color, dtype=np.float32)[None, None, :]
        alpha = 0.36 * shade[..., None]
        overlay = np.where(mask[..., None], overlay * (1.0 - alpha) + target * alpha, overlay)
        canvas = np.clip(overlay, 0, 255).astype(np.uint8)
        edge_mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_GRADIENT,
                                     np.ones((3, 3), np.uint8)).astype(bool)
        canvas[edge_mask] = color
    _top_banner(canvas, f"{title} true SMPL-X triangle silhouette (no furniture occlusion)")
    return canvas, int(mask.sum()), stats


def _side_by_side(left, right):
    height, width = left.shape[:2]
    gap = 8
    canvas = np.full((height, width * 2 + gap, 3), 24, dtype=np.uint8)
    canvas[:, :width] = left
    canvas[:, width + gap:] = right
    return canvas


def generate_visualizations(views, furniture, triplet, before, after, frontend_trace, output_dir,
                            faces):
    """Generate real-image, real-detection and projected-pose comparison assets."""
    output_dir = Path(output_dir)
    vis = output_dir / "visualization"
    vis.mkdir(parents=True, exist_ok=True)
    cameras = local_cameras(triplet.records, {"world_from_furniture": triplet.world.tolist()})
    observations = frontend_trace["observations"]
    metadata = {
        "method": "local_cameras + raw K/R/t -> furniture-frame projection applied once",
        "coordinate_system": "furniture metres; camera projection pixels; no second axis transform",
        "left_right": {
            "anatomical_left_joints": sorted(LEFT_JOINTS),
            "anatomical_right_joints": sorted(RIGHT_JOINTS),
            "edge_color_legend": {"left": "cyan", "right": "orange", "center": "white"},
            "keypoint_color_legend": {"left": "cyan", "right": "orange", "center": "green"},
            "rule": "left/right are SMPL-X anatomical indices, not image pixel side",
        },
        "camera_order": list(triplet.camera_ids),
        "cameras": [],
        "files": {},
    }
    v1_joints = before["joints"].detach().cpu().numpy()
    refined_joints = after["joints"].detach().cpu().numpy()
    v1_vertices = before["vertices"].detach().cpu().numpy()
    refined_vertices = after["vertices"].detach().cpu().numpy()
    faces = np.asarray(faces)
    for index, (camera, raw_record) in enumerate(zip(cameras, triplet.records, strict=True)):
        image_path = Path(views) / raw_record["image"]
        rgb = _load_rgb(image_path)
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        cam_id = raw_record["id"]
        ref_file = f"reference_{cam_id}.png"
        _save_rgb(vis / ref_file, rgb)
        key_file = f"keypoints_{cam_id}.png"
        key_bgr, key_counts = _draw_keypoints(bgr, observations[index], camera)
        _save_rgb(vis / key_file, cv2.cvtColor(key_bgr, cv2.COLOR_BGR2RGB))
        v1_file = f"v1_skeleton_{cam_id}.png"
        v1_bgr, v1_projected = _draw_skeleton(bgr, v1_joints, camera, f"Unified v1 {cam_id}")
        _save_rgb(vis / v1_file, cv2.cvtColor(v1_bgr, cv2.COLOR_BGR2RGB))
        ref_file_skel = f"refined_skeleton_{cam_id}.png"
        refined_bgr, refined_projected = _draw_skeleton(
            bgr, refined_joints, camera, f"Geometry Refiner v2 {cam_id}")
        _save_rgb(vis / ref_file_skel, cv2.cvtColor(refined_bgr, cv2.COLOR_BGR2RGB))
        cmp_file = f"compare_{cam_id}.png"
        _save_rgb(vis / cmp_file, cv2.cvtColor(
            _side_by_side(v1_bgr, refined_bgr), cv2.COLOR_BGR2RGB))
        mesh_v1_file = f"mesh_v1_{cam_id}.png"
        mesh_v1_bgr, mesh_v1_count, mesh_v1_stats = _draw_mesh(
            bgr, v1_vertices, faces, camera, "Unified v1", COLORS_BGR["mesh_v1"])
        _save_rgb(vis / mesh_v1_file, cv2.cvtColor(mesh_v1_bgr, cv2.COLOR_BGR2RGB))
        mesh_ref_file = f"mesh_refined_{cam_id}.png"
        mesh_ref_bgr, mesh_ref_count, mesh_ref_stats = _draw_mesh(
            bgr, refined_vertices, faces, camera, "Geometry Refiner v2",
            COLORS_BGR["mesh_refined"])
        _save_rgb(vis / mesh_ref_file, cv2.cvtColor(mesh_ref_bgr, cv2.COLOR_BGR2RGB))
        metadata["cameras"].append({
            "camera_id": cam_id, "image": raw_record["image"],
            "width": int(bgr.shape[1]), "height": int(bgr.shape[0]),
            "valid_keypoints": key_counts["valid"], "missing_keypoints": key_counts["missing"],
            "v1_projected_joints": int(sum(p is not None and np.isfinite(p).all() for p in v1_projected)),
            "refined_projected_joints": int(sum(p is not None and np.isfinite(p).all() for p in refined_projected)),
            "mesh_v1_projected_pixels": mesh_v1_count,
            "mesh_refined_projected_pixels": mesh_ref_count,
            "mesh_v1_raster": mesh_v1_stats, "mesh_refined_raster": mesh_ref_stats,
            "mesh_projection_method": "true SMPL-X faces + vertices, CPU triangle rasterization with z-buffer and near-plane clipping; silhouette does not include furniture occlusion",
            "files": {
                "reference": f"visualization/{ref_file}",
                "keypoints": f"visualization/{key_file}",
                "v1_skeleton": f"visualization/{v1_file}",
                "refined_skeleton": f"visualization/{ref_file_skel}",
                "comparison": f"visualization/{cmp_file}",
                "mesh_v1": f"visualization/{mesh_v1_file}",
                "mesh_refined": f"visualization/{mesh_ref_file}",
            },
        })
    metadata["files"]["side_by_side"] = {c["camera_id"]: c["files"]["comparison"]
                                         for c in metadata["cameras"]}
    (output_dir / "visualization" / "metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return metadata
