"""Load and identify training checkpoints through the explicit course asset root."""

from __future__ import annotations

from hashlib import sha256
from pathlib import Path

import torch

from azimuth.core.assets import asset_path, digest

TRAINING_CHECKPOINTS = {
    "local": "unified.local",
    "regress900": "unified.regress900",
    "gate_240": "unified.gate_240",
    "decoder_30": "unified.decoder_30",
}


def checkpoint_path(name: str) -> Path:
    if name not in TRAINING_CHECKPOINTS:
        raise ValueError(f"Unknown training checkpoint {name!r}")
    return asset_path(TRAINING_CHECKPOINTS[name])


def load_checkpoint(name: str, *, map_location="cpu"):
    path = checkpoint_path(name)
    saved = torch.load(path, map_location=map_location, weights_only=True)
    return saved, {
        "name": name,
        "asset_id": TRAINING_CHECKPOINTS[name],
        "path": str(path),
        "bytes": path.stat().st_size,
        "sha256": digest(path),
    }


def parameter_summary(module) -> dict:
    parameters = [(name, tuple(value.shape), int(value.numel()))
                  for name, value in module.named_parameters()]
    buffers = [(name, tuple(value.shape), int(value.numel()))
               for name, value in module.named_buffers()]
    return {
        "parameter_count": sum(item[2] for item in parameters),
        "trainable_count": sum(int(value.numel()) for value in module.parameters() if value.requires_grad),
        "parameters": [{"name": n, "shape": s, "numel": c} for n, s, c in parameters],
        "buffers": [{"name": n, "shape": s, "numel": c} for n, s, c in buffers],
    }


def state_hash(state: dict) -> str:
    hasher = sha256()
    for name in sorted(state):
        value = state[name]
        hasher.update(name.encode("utf-8"))
        if isinstance(value, torch.Tensor):
            tensor = value.detach().cpu().contiguous()
            hasher.update(str(tensor.dtype).encode("ascii"))
            hasher.update(str(tuple(tensor.shape)).encode("ascii"))
            hasher.update(tensor.numpy().tobytes())
        else:
            hasher.update(repr(value).encode("utf-8"))
    return hasher.hexdigest()
