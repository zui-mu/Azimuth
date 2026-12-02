"""Observe the frozen v2 optimizer without changing its update loop."""

from pathlib import Path

import numpy as np
import torch

from . import p9a_v2_gpu as v2
from .body import save_shape_pose


KNEE_JOINTS = (4, 5)
KNEE_COLUMNS = ("step", "left_knee_deg", "right_knee_deg")


def knee_flexion_deg(rotvec_rad):
    """Evaluate the frozen joint_prior knee formula on native [..., 2, 3] rotations."""
    from scipy.spatial.transform import Rotation

    angles = np.asarray(rotvec_rad, dtype=np.float64)
    if angles.shape[-2:] != (2, 3) or not np.isfinite(angles).all():
        raise ValueError("Expected finite left/right knee rotation vectors in native axes.")
    matrix = Rotation.from_rotvec(angles.reshape(-1, 3)).as_matrix()
    degrees = np.rad2deg(np.arctan2(matrix[:, 2, 1], matrix[:, 1, 1]))
    return degrees.reshape(angles.shape[:-1])


class _RecordingBody:
    """Record exactly the native q/t accepted by the real body forward."""

    def __init__(self, body, device):
        self.body = body
        self.model_to_chair = body.model_to_chair
        self.index = torch.tensor(KNEE_JOINTS, device=device)
        self.step0 = None
        self.knees = []

    def __call__(self, q, t):
        if self.step0 is None:
            self.step0 = q.detach().clone(), t.detach().clone()
        self.knees.append(q.detach().index_select(0, self.index))
        return self.body(q, t)


def optimize(body, energy, start, config, path, betas):
    """Run exactly v2 and seal internal step-zero and full-resolution knee sidecars."""
    path = Path(path)
    observed = _RecordingBody(body, start[1].device)
    curves, row = v2._optimize(observed, energy, start, config, path, betas)
    if observed.step0 is None or len(observed.knees) != row["steps"] + 1:
        raise RuntimeError("Expected one internal body evaluation per frozen optimizer step.")

    q0, t0 = (value.cpu().numpy() for value in observed.step0)
    rotvec_rad = torch.stack(observed.knees).cpu().numpy()
    degrees = knee_flexion_deg(rotvec_rad)
    values = np.column_stack((np.arange(len(rotvec_rad)), degrees))
    step0_path = path.with_name(f"{path.stem}_step0.npz")
    knee_path = path.with_name(f"{path.stem}_knees.npz")
    save_shape_pose(step0_path, q0, t0, betas)
    np.savez(knee_path, columns=np.asarray(KNEE_COLUMNS), values=values, rotvec_rad=rotvec_rad)
    row["step0"] = dict(file=step0_path.name, sha256=v2._sha(step0_path),
                        pose_sha256=v2._pose_hash(q0, t0))
    row["knees"] = dict(file=knee_path.name, sha256=v2._sha(knee_path),
                        columns=KNEE_COLUMNS, rows=len(values))
    return curves, row
