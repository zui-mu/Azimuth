"""Read-only wrist, shoe/foot landmark and MCP diagnostics for a sealed G1 cache."""

import numpy as np

from ..camera.track import camera_from_record
from .coarse import triangulate_point


# Zero-based COCO WholeBody positions and the established SMPL-X surface map.
# The latter locates heel/toe proxies on the fixed template topology.
FEET = ((17, "big_toe", 5770), (18, "small_toe", 5780), (19, "heel", 8846),
        (20, "big_toe", 8463), (21, "small_toe", 8474), (22, "heel", 8635))
DIGITS = ("index", "middle", "ring", "pinky")


def blocked_by_cad(origin, point, triangles):
    direction = point - origin
    first, second = triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]
    p = np.cross(direction, second)
    area = np.einsum("ij,ij->i", first, p)
    inverse = np.divide(1., area, out=np.zeros_like(area), where=np.abs(area) > 1e-12)
    delta = origin - triangles[:, 0]
    u = np.einsum("ij,ij->i", delta, p) * inverse
    q = np.cross(delta, first)
    v = (q @ direction) * inverse
    fraction = np.einsum("ij,ij->i", second, q) * inverse
    return bool(((u >= -1e-9) & (v >= -1e-9) & (u+v <= 1+1e-9) &
                 (fraction > 1e-6) & (fraction < 1-1e-6)).any())


def hand_frame(wrist, index, pinky):
    points = (wrist, index, pinky)
    common = sorted(set.intersection(*(set(row["support"]) for row in points)))
    if len(common) < 2 or any(row["point_m"] is None for row in points):
        return {"status": "insufficient_common_views", "common_views": common}
    w, i, p = (np.asarray(row["point_m"], dtype=float) for row in points)
    axis, span = (i+p)/2. - w, p-i
    normal = np.cross(axis, span)
    length, width = np.linalg.norm(axis), np.linalg.norm(span)
    if min(length, width) < .015 or np.linalg.norm(normal) < .15*length*width:
        return {"status": "degenerate", "common_views": common}
    return {"status": "observed", "common_views": common, "wrist_to_mcp_axis": (axis/length).tolist(),
            "unoriented_palm_plane_normal": (normal/np.linalg.norm(normal)).tolist()}


def landmarks():
    out = {}
    for side, body, hand, joint, start, mapped in (
        ("left", 9, 91, 20, 96, (25, 28, 34, 31)),
        ("right", 10, 112, 21, 117, (40, 43, 49, 46)),
    ):
        out[f"{side}_wrist"] = (body, "joint", joint, .30)
        out[f"{side}_hand_crop_wrist"] = (hand, "joint_proxy", joint, .45)
        for number, (digit, index) in enumerate(zip(DIGITS, mapped, strict=True)):
            out[f"{side}_{digit}_mcp"] = (start+4*number, "joint_proxy", index, .45)
        out[f"{side}_thumb_mcp"] = (None, "unmapped", None, None)
    for idx, name, vertex in FEET:
        side = "left" if idx <= 19 else "right"
        out[f"{side}_{name}"] = (idx, "surface_proxy", vertex, .30)
    return out


def diagnose(observations, truth, cad_vertices, cad_faces):
    detected = observations["raw_detector"]
    cameras = [camera_from_record(row) for row in observations["cameras"]]
    if (observations["source"] != "DWPose" or len(cameras) != 4
            or [row["id"] for row in detected] != [camera.id for camera in cameras]):
        raise ValueError("Expected the sealed four-view G1 DWPose cache")
    triangles = cad_vertices[cad_faces]
    rows = {}
    for name, (key, kind, index, threshold) in landmarks().items():
        if key is None:
            rows[name] = {"status": "unmapped", "point_kind": kind, "point_m": None, "support": [],
                          "error_mm": None, "reason": "Thumb MCP has no validated same-site reference in this map"}
            continue
        target = truth["vertices" if kind == "surface_proxy" else "joints"][index]
        xy = np.full((4, 2), np.nan)
        confidence, valid = np.zeros(4), np.zeros(4, dtype=bool)
        evidence = {}
        for i, (camera, raw) in enumerate(zip(cameras, detected, strict=True)):
            truth_uv, depth = camera.project(target)
            blocked = blocked_by_cad(-camera.R.T@camera.t, target, triangles) if depth > .04 else None
            visible_reference = depth > .04 and (truth_uv >= 0).all() and (
                truth_uv < [camera.width, camera.height]).all()
            if raw["body_detected"]:
                xy[i], confidence[i] = raw["uv133_px"][key], raw["scores133"][key]
            in_frame = (xy[i] >= 0).all() and (xy[i] < [camera.width, camera.height]).all()
            valid[i] = confidence[i] >= threshold and in_frame and blocked is not True
            evidence[camera.id] = {"person_detected": raw["body_detected"], "score": float(confidence[i]),
                                   "detection_in_frame": bool(in_frame), "reference_in_frame": bool(visible_reference),
                                   "reference_cad_occluded": blocked, "self_occlusion": "unverified"}
        result = triangulate_point(cameras, xy, confidence, valid)
        comparable = result["point_m"] is not None and all(evidence[v]["reference_in_frame"]
                                                           for v in result["support"])
        distance = float(np.linalg.norm(np.asarray(result["point_m"])-target)*1000.) if comparable else None
        result.update(point_kind=kind, dwpose_index=key, reference_index=index, min_score=threshold,
                      views=evidence, error_mm=distance if kind == "joint" else None,
                      reference_proxy_distance_mm=distance if kind != "joint" else None)
        rows[name] = result
    palms = {side: hand_frame(rows[f"{side}_wrist"], rows[f"{side}_index_mcp"], rows[f"{side}_pinky_mcp"])
             for side in ("left", "right")}
    return {"points": rows, "palms": palms, "diagnostic_only": True,
            "visibility": "Frozen detector confidence and native pixel bounds, with separate CAD ray exclusion; "
                          "a known reference point inside the image is not a self-visibility label."}
