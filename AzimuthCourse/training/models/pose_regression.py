"""Pose Regression training model reuses the exact inference UpperPose network.

Two explicit construction paths are provided:
- `from_lower_checkpoint` -> real historical initialization from the frozen
  lower-body step-1200 checkpoint (deep-copied hand regressors + new states head).
- `from_regression_checkpoint` -> restore/evaluation or explicit fine-tuning
  from an already trained Regression checkpoint.
The formal regress900 and the frozen lower initializer are never confused.
"""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import torch
from torch import nn

from azimuth.prediction.unified._core.stability_model import StabilityPose
from azimuth.prediction.unified._core.upper_model import UpperPose as SharedUpperPose

SIDES = ("left", "right")
EXPECTED_TRAINABLE_PARAMETERS = 24485
EXPECTED_FROZEN_PARAMETERS = 1154287
EXPECTED_TOTAL_PARAMETERS = EXPECTED_TRAINABLE_PARAMETERS + EXPECTED_FROZEN_PARAMETERS


def _payload(checkpoint):
    if isinstance(checkpoint, (str, Path)):
        path = Path(checkpoint)
        if not path.is_file():
            raise FileNotFoundError(path)
        return torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(checkpoint, dict):
        return checkpoint
    raise ValueError("Checkpoint must be a path or payload dictionary")


def _parameter_count(parameters):
    return int(sum(parameter.numel() for parameter in parameters))


def validate_parameter_split(model):
    trainable = _parameter_count(model.trainable_parameters())
    frozen = _parameter_count(model.frozen_parameters())
    if trainable != EXPECTED_TRAINABLE_PARAMETERS:
        raise ValueError(f"Trainable Regression parameter count {trainable} != {EXPECTED_TRAINABLE_PARAMETERS}")
    if frozen != EXPECTED_FROZEN_PARAMETERS:
        raise ValueError(f"Frozen Regression parameter count {frozen} != {EXPECTED_FROZEN_PARAMETERS}")
    if trainable + frozen != EXPECTED_TOTAL_PARAMETERS:
        raise ValueError("Regression total parameter count differs")
    return {"trainable": trainable, "frozen": frozen, "total": trainable + frozen}


class TrainableUpperPose(SharedUpperPose):
    """Same parameters/forward as inference UpperPose; only regressors/states trainable."""

    def __init__(self, body, state):
        super().__init__(body, state)
        self.variant = "regress"
        self.backbone.requires_grad_(False)
        self.regressors.requires_grad_(True)
        self.states.requires_grad_(True)
        self.initializer_identity = None

    @classmethod
    def from_lower_checkpoint(cls, body, checkpoint, *, expected_variant="frozen",
                              expected_step=1200):
        """Construct from the frozen lower-body checkpoint, never from regress900."""
        payload = _payload(checkpoint)
        if payload.get("variant") != expected_variant:
            raise ValueError(
                f"Expected lower initializer variant {expected_variant!r}, got {payload.get('variant')!r}")
        if payload.get("step") != expected_step:
            raise ValueError(f"Expected lower initializer step {expected_step}, got {payload.get('step')!r}")
        state = payload.get("model_state")
        if not isinstance(state, dict) or not state:
            raise ValueError("Lower initializer lacks model_state")
        if any(name.startswith(("regressors.", "states.", "ik.", "backbone.")) for name in state):
            raise ValueError("Lower initializer contains trained Regression/IK parameters")
        backbone = StabilityPose(body, state)
        backbone.load_state_dict(state, strict=True)
        backbone.requires_grad_(False)
        model = cls.__new__(cls)
        nn.Module.__init__(model)
        model.variant = "regress"
        model.backbone = backbone
        model.regressors = deepcopy(nn.ModuleList(
            [backbone.base.part_residual[f"{side}_hand"] for side in SIDES]))
        width = model.regressors[0][0].in_features
        model.states = nn.Linear(width, 3)
        nn.init.zeros_(model.states.weight)
        model.states.bias.data.copy_(torch.tensor([-1.0, -1.0, 1.0]))
        model.requires_grad_(False)
        model.backbone.requires_grad_(False)
        model.regressors.requires_grad_(True)
        model.states.requires_grad_(True)
        model.initializer_identity = {
            "variant": payload.get("variant"), "step": payload.get("step"),
            "path": str(checkpoint) if isinstance(checkpoint, (str, Path)) else None,
        }
        validate_parameter_split(model)
        return model

    @classmethod
    def from_regression_checkpoint(cls, body, checkpoint, *, trainable=False):
        """Restore/evaluate a Regression checkpoint; optionally re-enable training."""
        payload = _payload(checkpoint)
        if payload.get("variant") != "regress":
            raise ValueError(f"Expected regression checkpoint variant 'regress', got {payload.get('variant')!r}")
        if any(key in payload for key in ("ik",)) or str(payload.get("variant")) == "ik":
            raise ValueError("IK candidate checkpoint is not a Regression checkpoint")
        state = payload.get("model_state")
        if not isinstance(state, dict) or not state:
            raise ValueError("Regression checkpoint lacks model_state")
        step = payload.get("step")
        if step is not None and (type(step) is not int or step < 0):
            raise ValueError("Regression checkpoint step must be a nonnegative integer")
        model = cls(body, state)
        model.variant = "regress"
        if trainable:
            model.requires_grad_(False)
            model.backbone.requires_grad_(False)
            model.regressors.requires_grad_(True)
            model.states.requires_grad_(True)
        else:
            model.requires_grad_(False)
        model.initializer_identity = payload.get("initializer")
        validate_parameter_split(model)
        return model

    def trainable_parameters(self):
        return list(self.regressors.parameters()) + list(self.states.parameters())

    def frozen_parameters(self):
        return list(self.backbone.parameters())


__all__ = [
    "SharedUpperPose", "TrainableUpperPose", "EXPECTED_TRAINABLE_PARAMETERS",
    "EXPECTED_FROZEN_PARAMETERS", "EXPECTED_TOTAL_PARAMETERS", "validate_parameter_split",
]
