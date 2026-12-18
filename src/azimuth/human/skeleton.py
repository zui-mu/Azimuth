"""SMPL-X joint names, hierarchy, index domains and skeleton invariants."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import torch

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
VERTEX_COUNT = 10475
FACE_COUNT = 20908
SIDES = {"left": 1, "right": -1}

JOINT_INDEX = {
    "pelvis": 0,
    "left_hip": 1,
    "right_hip": 2,
    "left_knee": 4,
    "right_knee": 5,
    "left_ankle": 7,
    "right_ankle": 8,
    "left_foot": 10,
    "right_foot": 11,
    "left_shoulder": 16,
    "right_shoulder": 17,
    "left_elbow": 18,
    "right_elbow": 19,
    "left_wrist": 20,
    "right_wrist": 21,
}
CANONICAL_JOINT_INDEX = {name: index for index, name in enumerate(JOINT_NAMES)}
JOINT_GROUPS = {
    "body": tuple(range(0, 22)),
    "jaw_eyes": tuple(range(22, 25)),
    "left_hand": tuple(range(25, 40)),
    "right_hand": tuple(range(40, 55)),
    "fingers": tuple(range(25, 55)),
    "face": tuple(range(22, 25)),
}
SKELETON_PARENT_INDICES = (
    0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19, 15, 15, 15, 20, 25,
    26, 20, 28, 29, 20, 31, 32, 20, 34, 35, 20, 37, 38, 21, 40, 41, 21, 43, 44, 21, 46, 47,
    21, 49, 50, 21, 52, 53,
)
SKELETON_PARENT_NAMES = tuple(JOINT_NAMES[index] for index in SKELETON_PARENT_INDICES)
BLENDER_JOINT_NAMES = JOINT_NAMES

_POSE_JOINTS = 22
_PACKED_DIM = _POSE_JOINTS * 3 + 3


def validate_joint_index(index, *, allow_negative=False):
    if isinstance(index, (bool, np.bool_)) or not isinstance(index, (int, np.integer)):
        raise ValueError("Joint index must be an integer")
    value = int(index)
    if value < 0 and not allow_negative:
        raise ValueError("Joint index must be non-negative")
    if value < -JOINT_COUNT or value >= JOINT_COUNT:
        raise ValueError(f"Joint index out of range [0, {JOINT_COUNT}): {value}")
    return value


def validate_vertex_index(index):
    if isinstance(index, (bool, np.bool_)) or not isinstance(index, (int, np.integer)):
        raise ValueError("Vertex index must be an integer")
    value = int(index)
    if value < 0 or value >= VERTEX_COUNT:
        raise ValueError(f"Vertex index out of range [0, {VERTEX_COUNT}): {value}")
    return value


def validate_face_index(index):
    if isinstance(index, (bool, np.bool_)) or not isinstance(index, (int, np.integer)):
        raise ValueError("Face index must be an integer")
    value = int(index)
    if value < 0 or value >= FACE_COUNT:
        raise ValueError(f"Face index out of range [0, {FACE_COUNT}): {value}")
    return value


def validate_index_domain(index, domain):
    if domain == "joint":
        return validate_joint_index(index)
    if domain == "vertex":
        return validate_vertex_index(index)
    if domain == "face":
        return validate_face_index(index)
    raise ValueError(f"Unknown index domain: {domain!r}")


def validate_parent_indices(parents):
    raw = np.asarray(parents) if isinstance(parents, np.ndarray) else parents
    if not isinstance(raw, (list, tuple, np.ndarray)):
        raise ValueError("Parent indices must be a sequence of integers")
    if isinstance(raw, np.ndarray) and raw.ndim != 1:
        raise ValueError("Parent indices must be one-dimensional")
    values = []
    for parent in raw:
        if isinstance(parent, (bool, np.bool_)) or not isinstance(parent, (int, np.integer)):
            raise ValueError("Parent indices must contain integers (not bool or float)")
        values.append(int(parent))
    if len(values) != JOINT_COUNT - 1 or any(parent < 0 or parent >= child for child, parent in enumerate(values, 1)):
        raise ValueError("Expected an ordered 55-joint SMPL-X kinematic tree")
    return tuple(values)


ROOT_SENTINELS = frozenset({-1, 0xFFFFFFFF, 0xFFFFFFFFFFFFFFFF})


def validate_kintree_table(table):
    array = np.asarray(table)
    if array.shape != (2, JOINT_COUNT) or array.dtype.kind not in "iu":
        raise ValueError("kintree_table must be an integer array with shape (2, 55)")
    if int(array[0, 0]) not in ROOT_SENTINELS:
        raise ValueError("kintree_table has an invalid root parent sentinel")
    if not np.array_equal(array[1], np.arange(JOINT_COUNT)):
        raise ValueError("kintree_table child indices must be unique ordered 0..54")
    return validate_parent_indices(array[0][1:])


class IndexDomain:
    """Explicit index domain; bare integers are validated only through their domain."""

    def __init__(self, name, count):
        self.name = name
        self.count = count

    def validate(self, index):
        if isinstance(index, (bool, np.bool_)) or not isinstance(index, (int, np.integer)):
            raise ValueError(f"{self.name} index must be an integer")
        value = int(index)
        if value < 0 or value >= self.count:
            raise ValueError(f"{self.name} index out of range [0, {self.count}): {value}")
        return value

    def validate_indices(self, indices):
        if isinstance(indices, torch.Tensor):
            if indices.dtype == torch.bool or indices.dtype not in (
                    torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64):
                raise ValueError(f"{self.name} indices must have integer dtype (not bool or float)")
            if indices.ndim != 1:
                raise ValueError(f"{self.name} indices must be one-dimensional")
            if indices.numel() and (bool((indices < 0).any()) or bool((indices >= self.count).any())):
                raise ValueError(f"{self.name} indices out of range [0, {self.count})")
            return indices
        if isinstance(indices, np.ndarray):
            if indices.ndim != 1 or indices.dtype.kind not in "iu":
                raise ValueError(f"{self.name} indices must be a one-dimensional integer array")
            if indices.size and (indices.min() < 0 or indices.max() >= self.count):
                raise ValueError(f"{self.name} indices out of range [0, {self.count})")
            return indices
        if isinstance(indices, (list, tuple)):
            values = [self.validate(value) for value in indices]
            return list(values)
        raise ValueError(f"{self.name} indices must be a 1D sequence/tensor, not {type(indices).__name__}")


JOINT_DOMAIN = IndexDomain("joint", JOINT_COUNT)
VERTEX_DOMAIN = IndexDomain("vertex", VERTEX_COUNT)
FACE_DOMAIN = IndexDomain("face", FACE_COUNT)


def validate_joint_indices(indices):
    return JOINT_DOMAIN.validate_indices(indices)


def validate_vertex_indices(indices):
    return VERTEX_DOMAIN.validate_indices(indices)


def validate_face_indices(indices):
    return FACE_DOMAIN.validate_indices(indices)


@dataclass(frozen=True)
class Skeleton:
    names: tuple = JOINT_NAMES
    parents: tuple = SKELETON_PARENT_INDICES
    rest_joints: np.ndarray | None = None

    def __post_init__(self):
        if tuple(self.names) != JOINT_NAMES:
            raise ValueError("Skeleton joint names differ from the registered 55-joint order")
        validate_parent_indices(self.parents)
        if self.rest_joints is not None:
            rest = np.asarray(self.rest_joints, dtype=float)
            if rest.shape != (JOINT_COUNT, 3) or not np.isfinite(rest).all():
                raise ValueError("rest_joints must be finite with shape (55, 3)")
            object.__setattr__(self, "rest_joints", rest)

    @property
    def parent_indices(self):
        return self.parents

    @property
    def parent_names(self):
        return tuple(self.names[index] for index in self.parents)

    @property
    def rest_bone_lengths(self):
        if self.rest_joints is None:
            raise ValueError("rest_joints are required for rest bone lengths")
        return np.linalg.norm(self.rest_joints[1:] - self.rest_joints[np.asarray(self.parents)], axis=-1)

    def parent_name(self, joint):
        joint = validate_joint_index(joint)
        if joint == 0:
            return self.names[0]
        return self.names[self.parents[joint - 1]]

    def rest_bone_length(self, joint):
        joint = validate_joint_index(joint)
        if joint == 0:
            raise ValueError("The pelvis has no parent bone length")
        if self.rest_joints is None:
            raise ValueError("rest_joints are required for rest bone lengths")
        return float(np.linalg.norm(self.rest_joints[joint] - self.rest_joints[self.parents[joint - 1]]))

    def joint_group(self, joint):
        joint = validate_joint_index(joint)
        for group, indices in JOINT_GROUPS.items():
            if joint in indices:
                return group
        raise ValueError(f"Joint {joint} has no group")

    def bone_segment(self, joint):
        joint = validate_joint_index(joint)
        if joint == 0:
            raise ValueError("The pelvis has no parent bone segment")
        if self.rest_joints is None:
            raise ValueError("rest_joints are required for bone segments")
        return self.parents[joint - 1], joint


__all__ = [
    "JOINT_NAMES", "JOINT_COUNT", "VERTEX_COUNT", "FACE_COUNT", "SIDES", "JOINT_INDEX",
    "CANONICAL_JOINT_INDEX", "JOINT_GROUPS", "SKELETON_PARENT_INDICES", "SKELETON_PARENT_NAMES",
    "BLENDER_JOINT_NAMES", "validate_joint_index", "validate_vertex_index", "validate_face_index",
    "validate_index_domain", "validate_parent_indices", "validate_kintree_table", "ROOT_SENTINELS",
    "IndexDomain", "JOINT_DOMAIN", "VERTEX_DOMAIN", "FACE_DOMAIN",
    "validate_joint_indices", "validate_vertex_indices", "validate_face_indices", "Skeleton",
]
