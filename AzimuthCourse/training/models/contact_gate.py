"""Contact Gate model reuses the exact inference DistanceGate definition."""

from azimuth.prediction.unified._core.mirror_gate import (
    DistanceGate,
    FEATURES,
    ORDER,
    RELATIVE_UPDATE_FRACTION,
    SIDES,
    load_gate,
    support_features,
)

__all__ = ["DistanceGate", "FEATURES", "ORDER", "RELATIVE_UPDATE_FRACTION",
           "SIDES", "load_gate", "support_features"]
