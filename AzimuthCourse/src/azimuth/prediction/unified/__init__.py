"""Standalone Azimuth Unified v1 research inference."""

from ._core.body import axis_angle_to_matrix
from ._core.c1_model import seat_gap
from ._core.contact_model import contact_geometry_inputs
from ._core.mesh_training import _BodySubset as BodySubset
from ._core.mirror_decoder import _pair_xy as pair_xy
from ._core.pose_net import pack_pose
from ._core.rail_box import box_sdf
from .cad_contract import validate_cad
from .evidence_contract import evidence_fingerprint, load_evidence_cache, save_evidence_cache, validate_evidence
from .manifest import verify_manifest
from .runtime import UnifiedV1


__all__ = [
    "BodySubset",
    "UnifiedV1",
    "axis_angle_to_matrix",
    "box_sdf",
    "contact_geometry_inputs",
    "evidence_fingerprint",
    "load_evidence_cache",
    "pack_pose",
    "pair_xy",
    "save_evidence_cache",
    "seat_gap",
    "validate_cad",
    "validate_evidence",
    "verify_manifest",
]
