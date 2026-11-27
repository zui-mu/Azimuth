"""Fixed-shape SMPL-X skinning and native pose archives for interaction generation."""

import numpy as np
import torch

from azimuth.body import BodyModel, JOINT_COUNT, MODEL_TO_CHAIR, POSE_SLICES


BETA_COUNT = 10


def _finite_float32(value, name, *shapes):
    if isinstance(value, torch.Tensor):
        if value.is_complex() or value.dtype == torch.bool:
            raise ValueError(f"{name} must contain real numbers.")
        value = value.detach().to(device="cpu", dtype=torch.float32).numpy()
    try:
        array = np.asarray(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a rectangular numeric array.") from exc
    if array.shape not in shapes or array.dtype.kind not in "fiu":
        raise ValueError(f"{name} must be a real numeric array with shape in {shapes}.")
    with np.errstate(over="ignore", invalid="ignore"):
        array = array.astype(np.float32, copy=False)
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must be finite in float32.")
    return array


class ShapeBodyModel(BodyModel):
    """Evaluate a fixed ten-coefficient shape with the public BodyModel forward API.

    The inherited forward supports joint-only and indexed-vertex evaluation.
    Rotations and translation use SMPL-X native axes. Outputs use chair metres.
    """

    def __init__(self, model_path, betas):
        coefficients = _finite_float32(betas, "betas", (BETA_COUNT,))
        super().__init__(model_path)
        self.register_buffer("betas", torch.from_numpy(coefficients.copy()))
        if not torch.any(self.betas):
            return

        if hasattr(model_path, "seek"):
            model_path.seek(0)
        with np.load(model_path, allow_pickle=False) as archive:
            if "shapedirs" not in archive:
                raise ValueError("Nonzero betas require SMPL-X shapedirs.")
            directions = archive["shapedirs"]
            if (directions.ndim != 3 or directions.shape[:2] != tuple(self.template.shape)
                    or directions.shape[2] < BETA_COUNT):
                raise ValueError("shapedirs must have shape (vertices, 3, at least 10).")
            directions = _finite_float32(
                directions[..., :BETA_COUNT], "shapedirs", (*self.template.shape, BETA_COUNT)
            )
            regressor = torch.as_tensor(archive["J_regressor"], dtype=self.template.dtype)

        template = self.template + torch.from_numpy(directions) @ self.betas
        rest_joints = regressor @ template
        if not torch.isfinite(template).all() or not torch.isfinite(rest_joints).all():
            raise ValueError("betas and SMPL-X shape data must produce finite vertices and joints.")
        self.template = template
        self.rest_joints = rest_joints
        self.joint_offsets = rest_joints[1:] - rest_joints[list(self.parents)]


def save_shape_pose(path, q, t, betas):
    """Save native q (55, 3), translation (3,) and betas (10,) as float32."""
    q = _finite_float32(q, "pose", (JOINT_COUNT, 3))
    t = _finite_float32(t, "transl", (3,))
    betas = _finite_float32(betas, "betas", (BETA_COUNT,))
    np.savez(
        path,
        **{name: q[indices].reshape(1, -1) for name, indices in POSE_SLICES.items()},
        transl=t.reshape(1, 3),
        betas=betas.reshape(1, BETA_COUNT),
        expression=np.zeros((1, 10), dtype=np.float32),
        model_to_chair=MODEL_TO_CHAIR,
        use_pca=False,
        flat_hand_mean=True,
    )


def load_shape_pose(path):
    """Read native q, translation and ten betas from a shape or legacy neutral NPZ."""
    archive = np.load(path, allow_pickle=False)
    if not isinstance(archive, np.lib.npyio.NpzFile):
        raise ValueError("Expected an SMPL-X pose NPZ archive.")
    with archive:
        try:
            betas = _finite_float32(archive["betas"], "betas", (BETA_COUNT,), (1, BETA_COUNT))
            expression = archive["expression"]
            _finite_float32(expression, "expression", (10,), (1, 10))
            if np.any(expression):
                raise ValueError("expression must be zero.")
            for name, expected in (("use_pca", False), ("flat_hand_mean", True)):
                flag = archive[name]
                if flag.size != 1 or flag.dtype.kind not in "bifu" or flag.item() != expected:
                    raise ValueError(f"{name} must be {expected} for literal hand rotations.")
            transform = archive["model_to_chair"]
            _finite_float32(transform, "model_to_chair", (3, 3))
            if not np.array_equal(transform, MODEL_TO_CHAIR):
                raise ValueError("Unexpected model_to_chair axis conversion.")

            q = np.empty((JOINT_COUNT, 3), dtype=np.float32)
            for name, indices in POSE_SLICES.items():
                count = indices.stop - indices.start
                part = _finite_float32(
                    archive[name], name, (3 * count,), (1, 3 * count), (count, 3), (1, count, 3)
                )
                q[indices] = part.reshape(count, 3)
            t = _finite_float32(archive["transl"], "transl", (3,), (1, 3))
        except KeyError as exc:
            raise ValueError(f"Missing pose archive field {exc.args[0]}.") from exc
    return q, t.reshape(3), betas.reshape(BETA_COUNT)
