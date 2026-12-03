"""Local asset identity and column-vector furniture-frame conventions for E1."""

from hashlib import file_digest
import re

import numpy as np


VERSION = "1.0"
UNITS = {"length": "m", "native_axis_angle": "rad", "position_error": "mm"}
AXES = {"x": "right", "y": "forward", "z": "up"}
SMPLX_NATIVE_AXES = "native_to_source_world=(-x,z,y)"
ROOT_OWNER = "armature.matrix_world"
BONE_NAMES = (
    "pelvis", "hip.L", "hip.R", "spine1", "knee.L", "knee.R", "spine2", "ankle.L",
    "ankle.R", "spine3", "foot.L", "foot.R", "neck", "collar.L", "collar.R", "head",
    "shoulder.L", "shoulder.R", "elbow.L", "elbow.R", "wrist.L", "wrist.R", "jaw", "eye.L", "eye.R",
) + tuple(
    f"{digit}{joint}.{side}"
    for side in ("L", "R") for digit in ("index", "middle", "pinky", "ring", "thumb")
    for joint in (1, 2, 3)
)
ASSET_FORMATS = {"cad": "obj", "source_body": "blend", "template": "npz",
                 "source_pose": "npz", "reference_pose": "npz", "body": "blend"}


class AssetError(ValueError):
    """Missing or incompatible E1 inputs."""


def sha256(path):
    if not path.is_file():
        raise AssetError(f"missing file: {path}")
    with path.open("rb") as source:
        return file_digest(source, "sha256").hexdigest()


def asset_identity(path, key):
    return {"asset_key": key, "format": path.suffix.lower().lstrip("."),
            "filename": path.name, "sha256": sha256(path)}


def check_identity(path, entry):
    if sha256(path) != entry["sha256"]:
        raise AssetError(f"SHA-256 mismatch for {entry['asset_key']}: {path}")
    if path.suffix.lower().lstrip(".") != entry["format"]:
        raise AssetError(f"format mismatch for {entry['asset_key']}: {path}")


def validate_rigid_transform(matrix, field):
    matrix = np.asarray(matrix, dtype=np.float64)
    if (matrix.shape != (4, 4) or not np.isfinite(matrix).all()
            or not np.allclose(matrix[3], [0., 0., 0., 1.], rtol=0, atol=1e-10)):
        raise AssetError(f"{field}: expected a finite rigid homogeneous matrix")
    rotation = matrix[:3, :3]
    if (not np.allclose(rotation.T @ rotation, np.eye(3), rtol=0, atol=2e-6)
            or not np.isclose(np.linalg.det(rotation), 1., rtol=0, atol=2e-6)):
        raise AssetError(f"{field}: expected a right-handed rigid transform with scale 1")
    return matrix


def placement_matrix():
    cosine, sine = np.cos(np.deg2rad(25.)), np.sin(np.deg2rad(25.))
    return np.array([[cosine, -sine, 0., .17], [sine, cosine, 0., -.65],
                     [0., 0., 1., .04], [0., 0., 0., 1.]])


def transform_points(matrix, points):
    matrix = validate_rigid_transform(matrix, "point transform")
    return np.asarray(points) @ matrix[:3, :3].T + matrix[:3, 3]


def validate_manifest(doc):
    if not isinstance(doc, dict) or doc.get("schema_version") != VERSION:
        raise AssetError("unsupported schema_version")
    if doc.get("units") != UNITS:
        raise AssetError("units: expected metres and native radians")
    if (doc.get("axes") != AXES or doc.get("ground_z_m") != 0.
            or doc.get("matrix_convention") != "column_vector"
            or doc.get("native_axes") != SMPLX_NATIVE_AXES):
        raise AssetError("invalid furniture axes, ground or matrix convention")
    if doc.get("root_owner") != ROOT_OWNER or doc.get("uniform_scale") != 1.:
        raise AssetError("invalid root transform ownership or uniform scale")
    for field in ("furniture_from_cad", "furniture_from_source_world",
                  "source_world_from_armature", "furniture_from_armature"):
        validate_rigid_transform(doc.get(field), field)
    if not np.array_equal(doc["furniture_from_cad"], np.eye(4)):
        raise AssetError("E1 requires the original CAD frame to equal the furniture frame")
    if not np.allclose(doc["furniture_from_armature"],
                       np.asarray(doc["furniture_from_source_world"]) @ doc["source_world_from_armature"],
                       rtol=0, atol=2e-6):
        raise AssetError("inconsistent furniture_from_armature composition")
    if doc.get("joint_order") != list(BONE_NAMES) or doc.get("betas") != [0.]*10:
        raise AssetError("unexpected SMPL-X joint order or shape")
    for role, extension in ASSET_FORMATS.items():
        entry = doc.get("assets", {}).get(role, {})
        filename = entry.get("filename", "")
        if (entry.get("format") != extension or not entry.get("asset_key")
                or not filename or filename in {".", ".."} or any(c in filename for c in ("/", "\\", ":"))
                or not re.fullmatch("[0-9a-f]{64}", entry.get("sha256", ""))):
            raise AssetError(f"invalid asset identity: {role}")
    binding = doc.get("binding", {})
    if (binding.get("vertices") != 10475 or binding.get("triangles") != 20908
            or len(binding.get("parents", [])) != len(BONE_NAMES)
            or not re.fullmatch("[0-9a-f]{64}", binding.get("sha256", ""))):
        raise AssetError("invalid SMPL-X binding receipt")
    elbow_basis = np.eye(4)
    elbow_basis[:3, :3] = np.asarray(doc.get("left_elbow_rest_basis"), dtype=np.float64).reshape(3, 3)
    validate_rigid_transform(elbow_basis, "left_elbow_rest_basis")
    return doc
