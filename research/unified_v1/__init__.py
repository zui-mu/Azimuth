"""Standalone Azimuth Unified v1 research inference."""

from ._core.body import axis_angle_to_matrix
from ._core.c1_model import seat_gap
from ._core.contact_model import contact_geometry_inputs
from ._core.mesh_training import _BodySubset as BodySubset
from ._core.mirror_decoder import _pair_xy as pair_xy
from ._core.pose_net import pack_pose
from ._core.rail_box import box_sdf
from .manifest import verify_manifest
from .runtime import UnifiedV1


def load_evidence_cache(path, key=None):
    """Read an existing v1 cue cache in the same format as its command line."""
    from .__main__ import load_cache

    return load_cache(path, key)


__all__ = [
    "BodySubset",
    "UnifiedV1",
    "axis_angle_to_matrix",
    "box_sdf",
    "contact_geometry_inputs",
    "load_evidence_cache",
    "pack_pose",
    "pair_xy",
    "seat_gap",
    "verify_manifest",
]
