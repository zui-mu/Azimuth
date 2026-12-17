"""Strict expanded checkpoint loading and network construction (R3-C).

Constructs FullBodyNet directly from the verified expanded checkpoint's
input_features/state/normal, while retaining outcome/decision/training-encoder
identity bindings. Only the frozen verified expanded geometry selection is
accepted; other selection modes are rejected explicitly, never silently rerouted.
"""

import hashlib
import json
from pathlib import Path

import torch

from azimuth.reconstruction.full_body_net import FullBodyNet


EXPECTED_INPUT_FEATURES = 2384
EXPECTED_OUTPUT_DIM = 69
EXPECTED_NORMAL_SHAPES = {"fixed": (55, 3), "mean": (69,), "scale": (69,)}
EXPECTED_GEOMETRY_WEIGHTS_SHA256 = "cea3bce88378780b13f03897a2c5ccadee70c75747f559fbb52f28e87fb29f31"


def _digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _require_finite_cpu_f32_tensor(tensor, shape, label):
    if not torch.is_tensor(tensor):
        raise ValueError(f"{label} must be a torch.Tensor")
    if tensor.dtype != torch.float32:
        raise ValueError(f"{label} dtype must be float32, got {tensor.dtype}")
    if tensor.device.type != "cpu":
        raise ValueError(f"{label} device must be cpu, got {tensor.device}")
    if tuple(tensor.shape) != tuple(shape):
        raise ValueError(f"{label} shape mismatch: {tuple(tensor.shape)} != {tuple(shape)}")
    if not bool(torch.isfinite(tensor.detach()).all().item()):
        raise ValueError(f"{label} contains non-finite values")


def validate_expanded_checkpoint(checkpoint, *, expected_step=None):
    if not isinstance(checkpoint, dict):
        raise ValueError("Expanded checkpoint must be a dict")
    required_top = {"state", "normal", "input_features", "step"}
    missing_top = sorted(required_top - set(checkpoint))
    if missing_top:
        raise ValueError(f"Expanded checkpoint missing required fields: {missing_top}")
    input_features = checkpoint["input_features"]
    if type(input_features) is not int or input_features != EXPECTED_INPUT_FEATURES:
        raise ValueError(f"Unsupported expanded checkpoint input_features: {input_features!r} (expected {EXPECTED_INPUT_FEATURES})")
    step = checkpoint["step"]
    if type(step) is not int:
        raise ValueError(f"Expanded checkpoint step must be int, got {type(step).__name__}")
    if expected_step is not None and step != expected_step:
        raise ValueError(f"Expanded checkpoint step {step} does not match training manifest selected step {expected_step}")
    state = checkpoint["state"]
    normal = checkpoint["normal"]
    if not isinstance(state, dict) or not isinstance(normal, dict):
        raise ValueError("Expanded checkpoint state/normal must be dicts")
    required_normal = set(EXPECTED_NORMAL_SHAPES)
    if set(normal) != required_normal:
        raise ValueError(f"Expanded checkpoint normal keys mismatch: {sorted(normal)} != {sorted(required_normal)}")
    for key, shape in EXPECTED_NORMAL_SHAPES.items():
        _require_finite_cpu_f32_tensor(normal[key], shape, f"normal.{key}")

    model = FullBodyNet(input_features)
    model_state = model.state_dict()
    missing = sorted(set(model_state) - set(state))
    unexpected = sorted(set(state) - set(model_state))
    if missing or unexpected:
        raise ValueError(f"Expanded checkpoint state_dict mismatch: missing={missing} unexpected={unexpected}")
    for key, expected_tensor in model_state.items():
        value = state[key]
        _require_finite_cpu_f32_tensor(value, tuple(expected_tensor.shape), f"state.{key}")
        if value.dtype != expected_tensor.dtype:
            raise ValueError(f"state.{key} dtype mismatch: {value.dtype} != {expected_tensor.dtype}")
        if tuple(value.shape) != tuple(expected_tensor.shape):
            raise ValueError(f"state.{key} shape mismatch: {tuple(value.shape)} != {tuple(expected_tensor.shape)}")
    incompatible = model.load_state_dict(state, strict=True)
    if list(incompatible.missing_keys) or list(incompatible.unexpected_keys):
        raise ValueError(f"strict state_dict loading was not complete: {incompatible}")
    for key, value in model.state_dict().items():
        if not torch.equal(value.detach().cpu(), state[key].detach().cpu()):
            raise ValueError(f"state_dict parameter/buffer did not restore exactly: {key}")
    model = model.eval()
    if model.training:
        raise ValueError("Expanded model must be in eval mode")
    for name, param in model.named_parameters():
        if param.dtype != torch.float32 or param.device.type != "cpu":
            raise ValueError(f"Expanded model parameter invalid dtype/device: {name}")
        if not bool(torch.isfinite(param.detach()).all().item()):
            raise ValueError(f"Expanded model parameter non-finite: {name}")
    if model.view[0].in_features != EXPECTED_INPUT_FEATURES or model.head[-1].out_features != EXPECTED_OUTPUT_DIM:
        raise ValueError("Expanded model input/output dimensions do not match the frozen runtime contract")
    return model, normal


def load_expanded_checkpoint(*, training_manifest_path, weights_path, geometry_decision_path,
                             geometry_training_path, encoder_path, lower_encoder_path):
    meta = _read_json(training_manifest_path)
    weights_digest = _digest(weights_path)
    if meta.get("sha256") != weights_digest:
        raise ValueError("Expanded model weights identity does not match training manifest")
    selected_fast = meta.get("selected_fast")
    if not isinstance(selected_fast, dict) or not isinstance(selected_fast.get("step"), int):
        raise ValueError("Expanded training manifest is missing selected_fast.step")
    expected_step = selected_fast["step"]

    checkpoint = torch.load(weights_path, weights_only=True, map_location="cpu")
    model, normal = validate_expanded_checkpoint(checkpoint, expected_step=expected_step)

    geometry_decision = _read_json(geometry_decision_path)
    if geometry_decision.get("selected") != "geometry":
        raise ValueError(f"Unsupported geometry model decision for expanded runtime: {geometry_decision.get('selected')!r}")
    geometry_training = _read_json(geometry_training_path)
    if geometry_training.get("weights_sha256") != EXPECTED_GEOMETRY_WEIGHTS_SHA256:
        raise ValueError("Geometry training manifest historical weights provenance changed")
    selected_run = geometry_decision.get("runs", {}).get("geometry")
    if not isinstance(selected_run, dict):
        raise ValueError("Geometry decision is missing selected geometry run metadata")
    for key in ("weights_sha256", "encoder_sha256", "lower_encoder_sha256"):
        if selected_run.get(key) != geometry_training.get(key):
            raise ValueError(f"Geometry decision/training metadata mismatch for {key}")
    if geometry_training.get("encoder_sha256") != _digest(encoder_path):
        raise ValueError("Upper encoder identity does not match geometry training manifest")
    if geometry_training.get("lower_encoder_sha256") != _digest(lower_encoder_path):
        raise ValueError("Lower encoder identity does not match geometry training manifest")
    return model, normal
