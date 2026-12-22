"""Target Decoder network reuses the exact inference ForwardRailTargets structure."""

from azimuth.prediction.unified._core.forward_rail import (
    ForwardRailTargets,
    configure_rail_mesh,
    witness_normal,
    candidate_displacement,
)
from azimuth.prediction.unified._core.rail_box import RailBoxSDF
from azimuth.prediction.unified._core.mirror_gate import MirrorGateInference
from azimuth.prediction.unified._core.upper_surface import mesh_lookup

__all__ = ["ForwardRailTargets", "configure_rail_mesh", "RailBoxSDF", "MirrorGateInference",
           "mesh_lookup", "witness_normal", "candidate_displacement"]
