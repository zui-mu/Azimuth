"""Pose Regression training model reuses the exact inference UpperPose network."""

from __future__ import annotations

from azimuth.prediction.unified._core.upper_model import UpperPose as SharedUpperPose


class TrainableUpperPose(SharedUpperPose):
    """Same parameters/forward as inference UpperPose; only regressors/states trainable."""

    def __init__(self, body, state):
        super().__init__(body, state)
        self.variant = "regress"
        self.backbone.requires_grad_(False)
        self.regressors.requires_grad_(True)
        self.states.requires_grad_(True)

    def trainable_parameters(self):
        return list(self.regressors.parameters()) + list(self.states.parameters())

    def frozen_parameters(self):
        return list(self.backbone.parameters())


__all__ = ["SharedUpperPose", "TrainableUpperPose"]
