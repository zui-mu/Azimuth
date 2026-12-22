"""Local Correction network reuses the exact inference ResidualModel."""

from azimuth.prediction.unified._core.local_calibration import (
    CAP,
    INPUT_SIZE,
    OUTPUTS,
    VALID_KEYS,
    ResidualModel,
    bounded,
    predict_rows,
    source_geometry,
    initial_geometry,
)

__all__ = ["CAP", "INPUT_SIZE", "OUTPUTS", "VALID_KEYS", "ResidualModel", "bounded",
           "predict_rows", "source_geometry", "initial_geometry"]
