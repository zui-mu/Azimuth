"""Packed SMPL-X parameter codec delegating to the shared human pose contract."""

from azimuth.human.pose import PACKED_DIM, unpack_pose as _unpack_pose


def unpack_pose(output, fixed_pose):
    return _unpack_pose(output, fixed_pose)


__all__ = ["PACKED_DIM", "unpack_pose"]
