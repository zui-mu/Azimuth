"""Known bilateral-palm tabletop fixtures for Node A validation."""

import numpy as np
from scipy.spatial.transform import Rotation
import torch

from .body import ShapeBodyModel


TABLE_LOW_M = (-0.48, 0.23, 1.06)
TABLE_HIGH_M = (0.48, 0.82, 1.10)
FLOOR_Z_M = 0.0
WRIST_PITCH_DEG = -3.0
WRIST_ROLL_DEG = 11.0
FINGER_EXTENSION_DEG = 15.0
THUMB_EXTENSION_DEG = 24.0
JAW_OPENING_DEG = 2.0
ARMS = ((16, 18, 20), (17, 19, 21))
SIDES = ("left", "right")
# Established Unified v1 heel, radial and ulnar palmar landmarks, in template topology.
PALM_LANDMARKS = (
    (4869, 4734, 4868, 4629, 4689, 4661, 4620, 4664, 4666, 5394, 5391, 4692),
    (7605, 7470, 7604, 7588, 7425, 7397, 7356, 7400, 7402, 8128, 8125, 7403),
)


def _table():
    x, y, z = TABLE_LOW_M
    X, Y, Z = TABLE_HIGH_M
    v = np.array([[x, y, z], [X, y, z], [X, Y, z], [x, Y, z],
                  [x, y, Z], [X, y, Z], [X, Y, Z], [x, Y, Z]])
    f = np.array([[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7],
                  [0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5],
                  [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7]], dtype=np.int64)
    return v, f


def _unit(vector):
    return vector / np.linalg.norm(vector)


def _rotation_between(source, target):
    source, target = _unit(source), _unit(target)
    cross = np.cross(source, target)
    length = np.linalg.norm(cross)
    cosine = source @ target
    if length < 1e-12:
        if cosine > 0.0:
            return np.eye(3)
        raise ValueError("Antiparallel bone alignment in the tabletop fixture.")
    return Rotation.from_rotvec(cross * (np.arctan2(length, cosine) / length)).as_matrix()


def _decode(body, q, t):
    with torch.inference_mode():
        vertices, _ = body(torch.from_numpy(q), torch.from_numpy(t))
    return vertices.numpy().astype(np.float64)


def _hands(body, q, finger_extension_deg=FINGER_EXTENSION_DEG,
           thumb_extension_deg=THUMB_EXTENSION_DEG):
    """Set grouped palmar-plane extension and select wrist-dominant palm samples."""
    v = body.template.numpy().astype(np.float64)
    j = body.rest_joints.numpy().astype(np.float64)
    w, faces = body.weights.numpy(), body.faces
    triangles = v[faces]
    normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    normals /= np.maximum(1e-10, np.linalg.norm(normals, axis=1, keepdims=True))
    centers = triangles.mean(axis=1)
    for i, (_, _, wrist) in enumerate(ARMS):
        base = 25 + 15 * i
        palm = v[list(PALM_LANDMARKS[i])]
        center = palm.mean(axis=0)
        normal = np.linalg.svd(palm - center, full_matrices=False)[2][-1]
        normal *= np.sign(normal @ (center - j[wrist]))
        forward = j[np.arange(base, base + 12, 3)].mean(axis=0) - j[wrist]
        forward = _unit(forward - (forward @ normal) * normal)
        frame = np.column_stack((forward, np.cross(normal, forward), normal))
        fingers = w[:, base:base + 15].sum(axis=1)
        hand = w[:, wrist] + fingers > 0.5
        along, ventral = (centers - j[wrist]) @ forward, (centers - j[wrist]) @ normal
        palm_candidates = np.unique(faces[
            hand[faces].all(axis=1) & (0.013 <= along) & (along <= 0.093)
            & (ventral >= 0.003) & (normals @ normal >= 0.4)
        ])
        samples = palm_candidates[w[palm_candidates, wrist] > fingers[palm_candidates]]

        # Project each digit's bone tangent into the palm plane. A one-axis local flexion
        # torque direction per bone preserves its in-plane heading, including thumb spread.
        for start in range(base, base + 15, 3):
            distal = start + 2
            tail = _unit(j[distal] - j[distal - 1])
            cap = v[w[:, distal] >= 0.45]
            advance = (cap - j[distal]) @ tail
            tip = cap[advance >= advance.max() - 0.004].mean(axis=0)
            chain = np.vstack((j[start:start + 3], tip))
            parent = np.eye(3)
            extension = thumb_extension_deg if start == base + 12 else finger_extension_deg
            for k, bone in enumerate(np.diff(chain, axis=0)):
                direction = _unit(parent @ bone)
                tangent = _unit(direction - (direction @ normal) * normal)
                axis = _unit(np.cross(tangent, normal))
                angle = -np.arctan2(direction @ normal, direction @ tangent)
                angle -= np.deg2rad(extension * (1.0, 0.5, 0.0)[k])
                q[start + k] = (parent.T @ axis) * angle
                parent = parent @ Rotation.from_rotvec(q[start + k]).as_matrix()
        yield frame, samples, np.unique(faces[hand[faces].any(axis=1)])


def _align_arm(q, j, t, transform, side, target, wrist_frame, pitch_deg=WRIST_PITCH_DEG,
               roll_deg=WRIST_ROLL_DEG):
    shoulder, elbow, wrist = ARMS[side]
    upper, lower = j[elbow] - j[shoulder], j[wrist] - j[elbow]
    a, b = np.linalg.norm(upper), np.linalg.norm(lower)
    reach = target @ transform - t - j[shoulder]
    d = np.linalg.norm(reach)
    if not abs(a - b) < d < a + b:
        raise ValueError("Standing tabletop fixture cannot reach the authored wrist landmark.")
    ray = reach / d
    sign = (-1, 1)[side]
    pole = np.array([sign, -0.30, -0.15]) @ transform
    pole = _unit(pole - (pole @ ray) * ray)
    along = (d**2 + a**2 - b**2) / (2.0 * d)
    elbow_offset = ray * along + pole * np.sqrt(a**2 - along**2)
    shoulder_rotation = _rotation_between(upper, elbow_offset)
    elbow_rotation = _rotation_between(lower, reach - elbow_offset)
    down = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])
    pitch = Rotation.from_rotvec([np.deg2rad(pitch_deg), 0.0, 0.0]).as_matrix()
    tilt = Rotation.from_rotvec([0.0, sign * np.deg2rad(roll_deg), 0.0]).as_matrix()
    wrist_rotation = transform.T @ tilt @ pitch @ down @ wrist_frame.T
    # Share axial twist with the forearm while preserving elbow/wrist positions.
    lower_goal = reach - elbow_offset
    aligned_elbow = wrist_rotation @ _rotation_between(lower, wrist_rotation.T @ lower_goal)
    twist = Rotation.from_matrix(aligned_elbow @ elbow_rotation.T).as_rotvec()
    elbow_rotation = Rotation.from_rotvec(0.75 * twist).as_matrix() @ elbow_rotation
    q[shoulder] = Rotation.from_matrix(shoulder_rotation).as_rotvec()
    q[elbow] = Rotation.from_matrix(shoulder_rotation.T @ elbow_rotation).as_rotvec()
    q[wrist] = Rotation.from_matrix(elbow_rotation.T @ wrist_rotation).as_rotvec()


def _stance(body):
    q = np.zeros((55, 3), dtype=np.float32)
    q[[1, 2], 2] = np.deg2rad([5.0, -5.0])
    q[[7, 8], 2] = -q[[1, 2], 2]
    # Keep the lip surfaces clear in this fixed pose without changing expression.
    q[22, 0] = np.deg2rad(JAW_OPENING_DEG)
    hands = list(_hands(body, q))
    t = np.zeros(3, dtype=np.float32)
    transform = body.model_to_chair.numpy().astype(np.float64)
    initial = _decode(body, q, t)
    t[:] = (FLOOR_Z_M + 0.00065 - initial[:, 2].min()) * transform[2]
    joints = body.rest_joints.numpy().astype(np.float64)
    top_z = TABLE_HIGH_M[2]
    targets = np.array([[-0.38, 0.263, top_z + 0.030], [0.38, 0.263, top_z + 0.030]])
    # Two height updates couple the authored pitch and wrist position through full skinning.
    # The last decode measures the resulting pose. No online candidate search is involved.
    for step in range(3):
        for side, (frame, _, _) in enumerate(hands):
            _align_arm(q, joints, t, transform, side, targets[side], frame)
        vertices = _decode(body, q, t)
        if step < 2:
            targets[:, 2] += [top_z + 0.0008 - vertices[hand_ids, 2].min()
                              for _, _, hand_ids in hands]
    weights = body.weights.numpy()
    contacts = []
    for i, side in enumerate(SIDES):
        sole_weights = weights[:, [7 + i, 10 + i]].sum(axis=1)
        foot_ids = np.flatnonzero(sole_weights > 0.5)
        sole = foot_ids[initial[foot_ids, 2] <= initial[foot_ids, 2].min() + 0.015]
        for part, surface, ids in (("palm", "table_top", hands[i][1]), ("sole", "ground", sole)):
            contacts.append({"body_part": f"{side}_{part}", "surface": surface, "role": "support",
                             "samples": ids.tolist()})
    return q, t, contacts


def make_witnesses(model_path):
    """Yield (case_id, q, t, beta, CAD vertices, CAD faces, regions, contacts).

    The rigid tabletop is anchored in a furniture frame with ground at z=0.
    Body rotations and translation use native SMPL-X axes. Contact sample IDs
    refer to decoded body vertices, while named regions index the original CAD.
    """
    for name, values in (
        ("table_bilateral_palms_neutral", [0.0] * 10),
        ("table_bilateral_palms_shaped", [1.5, -1.0, 0.5, *([0.0] * 7)]),
    ):
        beta = np.asarray(values, dtype=np.float32)
        q, t, contacts = _stance(ShapeBodyModel(model_path, beta))
        vertices, faces = _table()
        yield name, q, t, beta, vertices, faces, {"table_top": [2, 3]}, contacts
