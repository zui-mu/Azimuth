"""Explicit runtime configuration with actual semantics and thread setup."""

from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
from threading import Lock

import torch

DEFAULT_RUNTIME = {"torch_threads": 4, "torch_interop_threads": 1}
SUPPORTED_RUNTIME_FIELDS = tuple(DEFAULT_RUNTIME)
_RUNTIME_LOCK = Lock()
_INTEROP_CONFIGURED = None
_CURRENT_THREADS = None


def _digest(path: Path) -> str:
    return sha256(Path(path).read_bytes()).hexdigest()


def read_runtime_config(config_path=None):
    """Parse a JSON runtime config; unsupported keys are rejected, not silently ignored."""
    if config_path is None:
        return {
            "path": None, "sha256": None, "applied": True,
            "settings": dict(DEFAULT_RUNTIME), "metadata_only": [],
        }
    path = Path(config_path)
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"invalid runtime config {path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise ValueError("runtime config must be a JSON object")
    unknown = sorted(set(raw) - set(SUPPORTED_RUNTIME_FIELDS))
    if unknown:
        raise ValueError(
            "Unsupported runtime config field(s): " + ", ".join(unknown) +
            "; supported applied fields are torch_threads and torch_interop_threads. "
            "Model weights, thresholds and algorithms cannot be changed through --config.")
    settings = dict(DEFAULT_RUNTIME)
    for key in SUPPORTED_RUNTIME_FIELDS:
        if key in raw:
            value = raw[key]
            if type(value) is not int or value < 1:
                raise ValueError(f"runtime config {key} must be a positive integer")
            settings[key] = value
    return {
        "path": str(path), "sha256": _digest(path), "applied": True,
        "settings": settings, "metadata_only": [],
    }


def configure_torch_runtime(*, torch_threads=4, torch_interop_threads=1):
    """Set torch threads once per process; repeated calls with same interop are safe."""
    global _INTEROP_CONFIGURED, _CURRENT_THREADS
    if type(torch_threads) is not int or torch_threads < 1:
        raise ValueError("torch_threads must be a positive integer")
    if type(torch_interop_threads) is not int or torch_interop_threads < 1:
        raise ValueError("torch_interop_threads must be a positive integer")
    with _RUNTIME_LOCK:
        if _INTEROP_CONFIGURED is None:
            torch.set_num_interop_threads(torch_interop_threads)
            _INTEROP_CONFIGURED = torch_interop_threads
        elif torch_interop_threads != _INTEROP_CONFIGURED:
            raise ValueError(
                f"torch_interop_threads already configured as {_INTEROP_CONFIGURED}; "
                f"cannot change to {torch_interop_threads} after process start")
        torch.set_num_threads(torch_threads)
        _CURRENT_THREADS = torch_threads
    return {"torch_threads": torch_threads, "torch_interop_threads": _INTEROP_CONFIGURED}


def apply_runtime_config(config_path=None):
    config = read_runtime_config(config_path)
    applied = configure_torch_runtime(**config["settings"])
    config["applied_threads"] = applied
    return config
