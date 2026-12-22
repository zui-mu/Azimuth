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


def _joint_color(joint_index, point_joint=False):
    if point_joint:
        return COLORS_BGR["keypoint"]
    if joint_index in LEFT_JOINTS:
        return COLORS_BGR["left"]
    if joint_index in RIGHT_JOINTS:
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
        if pa is None or pb is None:
            continue
        if not (np.isfinite(pa).all() and np.isfinite(pb).all()):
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
        cv2.circle(canvas, tuple(np.round(point).astype(int)), 4, _joint_color(index), -1, cv2.LINE_AA)
    cv2.putText(canvas, title, (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(canvas, "L=cyan R=orange detected=green", (12, canvas.shape[0] - 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (230, 230, 230), 1, cv2.LINE_AA)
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
    cv2.putText(canvas, f"Detected keypoints: {counts['valid']} valid, {counts['missing']} missing",
                (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (230, 230, 230), 1, cv2.LINE_AA)
    return canvas, counts


def _draw_mesh(bgr, vertices, faces, camera, title, color):
    canvas = bgr.copy()
    projected = project_furniture_points(vertices, camera)
    valid = [(i, p) for i, p in enumerate(projected) if p is not None and np.isfinite(p).all()
             and 0 <= p[0] < canvas.shape[1] and 0 <= p[1] < canvas.shape[0]]
    if valid:
        pts = np.asarray([p for _, p in valid], dtype=np.float32)
        hull = cv2.convexHull(pts).astype(np.int32)
        cv2.polylines(canvas, [hull], True, color, 2, cv2.LINE_AA)
        step = max(1, len(valid) // 400)
        for _, p in valid[::step]:
            cv2.circle(canvas, tuple(np.round(p).astype(int)), 1, color, -1, cv2.LINE_AA)
    cv2.putText(canvas, title + " lightweight mesh projection", (12, 24),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (230, 230, 230), 1, cv2.LINE_AA)
    return canvas, len(valid)


def _side_by_side(left, right, labels):
    height, width = left.shape[:2]
    gap = 8
    canvas = np.full((height, width * 2 + gap, 3), 24, dtype=np.uint8)
    canvas[:, :width] = left
    canvas[:, width + gap:] = right
    cv2.putText(canvas, labels[0], (12, height - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(canvas, labels[1], (width + gap + 12, height - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                (255, 255, 255), 1, cv2.LINE_AA)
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
            _side_by_side(v1_bgr, refined_bgr, ("Unified v1", "Geometry Refiner v2")),
            cv2.COLOR_BGR2RGB))
        mesh_v1_file = f"mesh_v1_{cam_id}.png"
        mesh_v1_bgr, mesh_v1_count = _draw_mesh(bgr, v1_vertices, faces, camera, "Unified v1",
                                                COLORS_BGR["mesh_v1"])
        _save_rgb(vis / mesh_v1_file, cv2.cvtColor(mesh_v1_bgr, cv2.COLOR_BGR2RGB))
        mesh_ref_file = f"mesh_refined_{cam_id}.png"
        mesh_ref_bgr, mesh_ref_count = _draw_mesh(bgr, refined_vertices, faces, camera,
                                                  "Geometry Refiner v2", COLORS_BGR["mesh_refined"])
        _save_rgb(vis / mesh_ref_file, cv2.cvtColor(mesh_ref_bgr, cv2.COLOR_BGR2RGB))
        metadata["cameras"].append({
            "camera_id": cam_id, "image": raw_record["image"],
            "width": int(bgr.shape[1]), "height": int(bgr.shape[0]),
            "valid_keypoints": key_counts["valid"], "missing_keypoints": key_counts["missing"],
            "v1_projected_joints": int(sum(p is not None and np.isfinite(p).all() for p in v1_projected)),
            "refined_projected_joints": int(sum(p is not None and np.isfinite(p).all() for p in refined_projected)),
            "mesh_v1_projected_vertices": mesh_v1_count,
            "mesh_refined_projected_vertices": mesh_ref_count,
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
