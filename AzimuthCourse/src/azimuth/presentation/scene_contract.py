"""Contracts and small geometric helpers for Blender presentation export."""

from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path

import numpy as np

JOINT_NAMES = (
    "pelvis", "hip.L", "hip.R", "spine1", "knee.L", "knee.R", "spine2", "ankle.L", "ankle.R",
    "spine3", "foot.L", "foot.R", "neck", "collar.L", "collar.R", "head", "shoulder.L", "shoulder.R",
    "elbow.L", "elbow.R", "wrist.L", "wrist.R", "jaw", "eye.L", "eye.R", "index1.L", "index2.L",
    "index3.L", "middle1.L", "middle2.L", "middle3.L", "pinky1.L", "pinky2.L", "pinky3.L",
    "ring1.L", "ring2.L", "ring3.L", "thumb1.L", "thumb2.L", "thumb3.L", "index1.R", "index2.R",
    "index3.R", "middle1.R", "middle2.R", "middle3.R", "pinky1.R", "pinky2.R", "pinky3.R",
    "ring1.R", "ring2.R", "ring3.R", "thumb1.R", "thumb2.R", "thumb3.R",
)
JOINT_COUNT = 55
PARENT_INDICES = (
    0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19, 15, 15, 15, 20, 25,
    26, 20, 28, 29, 20, 31, 32, 20, 34, 35, 20, 37, 38, 21, 40, 41, 21, 43, 44, 21, 46, 47,
    21, 49, 50, 21, 52, 53,
)
JOINT_PARENTS = tuple(JOINT_NAMES[index] for index in PARENT_INDICES)
VERTEX_COUNT = 10475
FACE_COUNT = 20908
MODEL_TO_CHAIR = np.array([[-1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]], dtype=float)
RESULT_ARRAYS = (
    "faces", "v1_pose", "v1_translation", "v1_packed", "v1_vertices", "v1_joints",
    "refined_pose", "refined_translation", "refined_packed", "refined_vertices", "refined_joints",
)
EXPECTED_SHAPES = {
    "faces": (FACE_COUNT, 3), "v1_pose": (55, 3), "v1_translation": (3,),
    "v1_packed": (69,), "v1_vertices": (VERTEX_COUNT, 3), "v1_joints": (55, 3),
    "refined_pose": (55, 3), "refined_translation": (3,), "refined_packed": (69,),
    "refined_vertices": (VERTEX_COUNT, 3), "refined_joints": (55, 3),
}
THRESHOLD_MM = 1.0
ROOT_ROTATION_MAX_ERROR = 2e-6
CAMERA_MAX_ERROR_PX = 0.5
EDIT_SPECS = (
    {"name": "left_elbow", "human": "refined", "bone": "elbow.L", "joint_index": 18,
     "axis": [1.0, 0.0, 0.0], "angle_deg": 20.0},
    {"name": "right_elbow", "human": "refined", "bone": "elbow.R", "joint_index": 19,
     "axis": [1.0, 0.0, 0.0], "angle_deg": 20.0},
    {"name": "left_knee", "human": "refined", "bone": "knee.L", "joint_index": 4,
     "axis": [1.0, 0.0, 0.0], "angle_deg": 15.0},
    {"name": "left_index_finger", "human": "refined", "bone": "index1.L", "joint_index": 25,
     "axis": [0.0, 0.0, 1.0], "angle_deg": 20.0},
    {"name": "initial_left_elbow", "human": "initial", "bone": "elbow.L", "joint_index": 18,
     "axis": [1.0, 0.0, 0.0], "angle_deg": 15.0},
)
EDITABLE_BONES = ("elbow.L", "elbow.R", "knee.L", "index1.L")


def sha256_file(path) -> str:
    h = sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def validate_result_archive(path):
    path = Path(path)
    if not path.is_file():
        raise ValueError(f"Missing result archive: {path}")
    with np.load(path, allow_pickle=False) as archive:
        if set(archive.files) != set(RESULT_ARRAYS):
            raise ValueError("Result archive must contain exactly the eleven declared arrays")
        arrays = {}
        for name in RESULT_ARRAYS:
            value = np.asarray(archive[name])
            if value.shape != EXPECTED_SHAPES[name]:
                raise ValueError(f"Result array {name} shape {value.shape} != {EXPECTED_SHAPES[name]}")
            if not np.isfinite(value).all():
                raise ValueError(f"Result array {name} contains NaN/Inf")
            arrays[name] = value.copy()
    faces = arrays["faces"]
    if faces.dtype.kind not in "iu" or faces.min() < 0 or faces.max() >= VERTEX_COUNT:
        raise ValueError("Result faces must index 0..10474")
    return arrays


def parse_obj(path):
    vertices, faces = [], []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if not parts or parts[0].startswith("#"):
            continue
        if parts[0] == "v" and len(parts) >= 4:
            vertices.append([float(x) for x in parts[1:4]])
        elif parts[0] == "f" and len(parts) >= 4:
            indices = []
            for token in parts[1:]:
                value = int(token.split("/")[0])
                indices.append(value - 1 if value > 0 else len(vertices) + value)
            if len(indices) != 4:
                raise ValueError("Expected quadrilateral faces for armchair_high")
            faces.append(indices)
    vertices = np.asarray(vertices, dtype=float)
    faces = np.asarray(faces, dtype=np.int64)
    if vertices.shape != (144, 3) or faces.shape != (108, 4):
        raise ValueError(f"Unexpected armchair OBJ topology: {vertices.shape} {faces.shape}")
    if not np.isfinite(vertices).all():
        raise ValueError("Non-finite furniture vertices")
    return vertices, faces


def validate_furniture(descriptor_path, obj_path):
    descriptor = read_json(descriptor_path)
    if not descriptor.get("id") or descriptor.get("units") != "m":
        raise ValueError("Expected registered armchair_high descriptor in metres")
    if abs(float(descriptor.get("floor_z", 0.0)) - (-0.45)) > 1e-9:
        raise ValueError("Unexpected armchair_high floor_z")
    if abs(float(descriptor.get("seat_contact", {}).get("z", 0.0))) > 1e-9:
        raise ValueError("Unexpected armchair_high seat_z")
    vertices, faces = parse_obj(obj_path)
    bounds_min, bounds_max = vertices.min(axis=0), vertices.max(axis=0)
    expected_min = np.array([-0.288, -0.220, -0.450])
    expected_max = np.array([0.288, 0.220, 0.414])
    if descriptor["id"] == "armchair_high" and not (np.allclose(bounds_min, expected_min, atol=1e-4)
            and np.allclose(bounds_max, expected_max, atol=1e-4)):
        raise ValueError("Furniture OBJ bounds differ from registered descriptor cues")
    if len(descriptor.get("collision_boxes") or []) != 18:
        raise ValueError("Expected 18 armchair_high furniture components")
    if descriptor["id"] != "armchair_high":
        from itertools import product
        if not np.isfinite([descriptor["floor_z"], descriptor["seat_contact"]["z"]]).all():
            raise ValueError("Invalid support heights")
        for i, box in enumerate(descriptor["collision_boxes"]):
            corners = sorted(product(*zip(box["min"], box["max"])))
            if not np.allclose(sorted(map(tuple, vertices[i*8:i*8+8])), corners, atol=1e-6, rtol=0):
                raise ValueError("OBJ component does not match registered CAD")
            local = faces[i*6:i*6+6]-8*i
            if local.min() < 0 or local.max() > 7 or len(set(map(frozenset,local))) != 6:
                raise ValueError("Unexpected component faces")
    return descriptor, vertices, faces, {"vertex_count": int(len(vertices)),
                                         "quad_count": int(len(faces)),
                                         "component_count": len(descriptor["collision_boxes"]),
                                         "bounds_min_m": bounds_min.tolist(),
                                         "bounds_max_m": bounds_max.tolist(),
                                         "floor_z_m": float(descriptor["floor_z"]),
                                         "seat_z_m": float(descriptor["seat_contact"]["z"])}


def axis_angle_to_matrix_numpy(angles):
    angles = np.asarray(angles, dtype=np.float64)
    x, y, z = angles[..., 0], angles[..., 1], angles[..., 2]
    zero = np.zeros_like(x)
    skew = np.stack((zero, -z, y, z, zero, -x, -y, x, zero), axis=-1).reshape(*angles.shape[:-1], 3, 3)
    theta = np.linalg.norm(angles, axis=-1, keepdims=True)[..., None]
    small = theta < 1e-8
    safe = np.where(small, 1.0, theta)
    sine = np.where(small, 1.0 - theta ** 2 / 6.0, np.sin(safe) / safe)
    cos_term = np.where(small, 0.5 - theta ** 2 / 24.0, (1.0 - np.cos(safe)) / (safe ** 2))
    identity = np.broadcast_to(np.eye(3), skew.shape)
    return identity + sine * skew + cos_term * (skew @ skew)


def matrix_to_axis_angle_numpy(matrix):
    matrix = np.asarray(matrix, dtype=np.float64)
    trace = np.trace(matrix)
    cos_angle = np.clip((trace - 1.0) / 2.0, -1.0, 1.0)
    angle = float(np.arccos(cos_angle))
    if angle < 1e-8:
        return np.zeros(3, dtype=np.float64)
    if abs(np.pi - angle) < 1e-5:
        diagonal = np.clip((np.diag(matrix) + 1.0) / 2.0, 0.0, 1.0)
        axis = np.sqrt(diagonal)
        index = int(np.argmax(axis))
        for j in range(3):
            if j != index:
                axis[j] = matrix[index, j] / (2.0 * axis[index]) if axis[index] > 1e-8 else 0.0
        axis /= max(np.linalg.norm(axis), 1e-12)
        return axis * angle
    axis = np.array([matrix[2, 1] - matrix[1, 2],
                     matrix[0, 2] - matrix[2, 0],
                     matrix[1, 0] - matrix[0, 1]]) / (2.0 * np.sin(angle))
    return axis * angle


def edited_pose_for_bone(pose, rest_basis, joint_index, *, axis, degrees):
    rest = np.asarray(rest_basis, dtype=float)
    axis_native = MODEL_TO_CHAIR.T @ (rest @ np.asarray(axis, dtype=float))
    delta = axis_angle_to_matrix_numpy(axis_native * np.deg2rad(float(degrees)))
    base = np.asarray(pose, dtype=float)
    matrix = axis_angle_to_matrix_numpy(base[joint_index]) @ delta
    result = base.copy()
    result[joint_index] = matrix_to_axis_angle_numpy(matrix)
    return result


def forward_course_body(body, pose, translation):
    import torch
    with torch.inference_mode():
        vertices, joints = body(torch.as_tensor(pose, dtype=torch.float32),
                                torch.as_tensor(translation, dtype=torch.float32))
    return {"vertices": vertices.numpy(), "joints": joints.numpy()}


def position_error(actual, expected):
    actual = np.asarray(actual, dtype=float)
    expected = np.asarray(expected, dtype=float)
    if actual.shape != expected.shape or not np.isfinite(actual).all() or not np.isfinite(expected).all():
        raise ValueError("Incompatible or non-finite geometry")
    errors = np.linalg.norm(actual - expected, axis=1) * 1000.0
    return {"count": int(len(errors)), "max_mm": float(errors.max()),
            "mean_mm": float(errors.mean()), "p95_mm": float(np.percentile(errors, 95)),
            "worst_index": int(errors.argmax())}
