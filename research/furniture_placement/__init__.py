"""Furniture placement: geometry-conditioned static interaction poses.

Reads a regionalised furniture asset and a neutral SMPL-X template only.
Images, cameras, registration and prior inference are outside this package.
"""
from .assets import FurnitureAsset, JointLimits, Region
from .signature import mirror_class, signature
from .verifier import Verdict, forward_mesh, verify

__all__ = [
    "FurnitureAsset",
    "JointLimits",
    "Region",
    "Verdict",
    "forward_mesh",
    "mirror_class",
    "signature",
    "verify",
]
