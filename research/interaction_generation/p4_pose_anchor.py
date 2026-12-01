"""Soft preservation of free-arm directions in the posed torso frame."""

from collections.abc import Iterable, Mapping, Sequence

import numpy as np

from .pose_priors import arm_vectors, body_axes, unit


_ARM_PARTS = ({"left_palm", "left_elbow"}, {"right_palm", "right_elbow"})
# Dominant SMPL-X skin labels for the collar, shoulder, elbow, wrist, and fingers.
_ARM_LABELS = ({13, 16, 18, 20, *range(25, 40)}, {14, 17, 19, 21, *range(40, 55)})
_CONSTRAINED_ROLES = {"support", "touch", "clearance"}
# Dimensionless chord residual amplitudes. Least squares squares these weights.
_UPPER_WEIGHT = .060
_FOREARM_WEIGHT = .075


def free_arm_sides(contacts: Iterable[Mapping], collision_labels: Iterable[int] = ()) -> tuple[int, ...]:
    """Return free sides in left (0), right (1) order.

    Pass the body label IDs from current exact CAD and blocking self collisions.
    Freeze the result while linearizing and comparing trials of the same iterate.
    """
    declared_parts = {row["body_part"] for row in contacts if row["role"] in _CONSTRAINED_ROLES}
    active_labels = set(collision_labels)
    return tuple(side for side, (parts, labels) in enumerate(zip(_ARM_PARTS, _ARM_LABELS))
                 if parts.isdisjoint(declared_parts) and labels.isdisjoint(active_labels))


def _local_directions(joints: np.ndarray, sides: Sequence[int]) -> np.ndarray:
    axes = np.stack(body_axes(joints), axis=-1)
    segments = np.stack([np.stack(arm_vectors(joints, side), axis=1) for side in sides], axis=1)
    return unit(segments) @ axes[:, None]


class FreeArmAnchor:
    """An upper-arm and forearm direction reference built from seed joints."""

    def __init__(self, seed_directions: np.ndarray):
        self._seed_directions = seed_directions

    @classmethod
    def from_seed(cls, seed_joints: np.ndarray) -> "FreeArmAnchor":
        """Capture the fixed per-arm reference from one `(J, 3)` joint array."""
        return cls(_local_directions(np.asarray(seed_joints)[None], (0, 1))[0])

    def residual(self, joints: np.ndarray, sides: Sequence[int]) -> np.ndarray:
        """Return `(N, 6 * len(sides))` residuals for one pose or a batch.

        Each side contributes its upper-arm then forearm unit-direction delta
        in the torso frame, scaled by .060 and .075 respectively.
        """
        joints = np.asarray(joints)
        if joints.ndim == 2:
            joints = joints[None]
        if not len(sides):
            return np.empty((len(joints), 0))

        delta = _local_directions(joints, sides) - self._seed_directions[list(sides)]
        delta *= np.array([_UPPER_WEIGHT, _FOREARM_WEIGHT])[:, None]
        return delta.reshape(len(joints), 6 * len(sides))
