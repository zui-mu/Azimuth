"""Explicit runtime configuration with actual semantics and thread setup."""

from __future__ import annotations

from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import sys
from threading import Lock

import cv2
import numpy as np
import torch

DEFAULT_RUNTIME = {"torch_threads": 4, "torch_interop_threads": 1}
DEFAULT_OPENCV_THREADS = 2
SUPPORTED_RUNTIME_FIELDS = ("torch_threads", "torch_interop_threads", "opencv_threads")
_RUNTIME_LOCK = Lock()
_INTEROP_CONFIGURED = None
_CURRENT_THREADS = None
_CURRENT_OPENCV_THREADS = None


def _digest(path: Path) -> str:
    return sha256(Path(path).read_bytes()).hexdigest()


def read_runtime_config(config_path=None):
    """Parse a JSON runtime config; unsupported keys are rejected, not silently ignored."""
    if config_path is None:
        return {
            "path": None, "sha256": None, "applied": True,
            "settings": {**DEFAULT_RUNTIME, "opencv_threads": DEFAULT_OPENCV_THREADS},
            "metadata_only": [],
            "opencv_threads": DEFAULT_OPENCV_THREADS,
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
            "; supported applied fields are torch_threads, torch_interop_threads and opencv_threads. "
            "Model weights, thresholds and algorithms cannot be changed through --config.")
    settings = dict(DEFAULT_RUNTIME)
    if "opencv_threads" in raw:
        settings["opencv_threads"] = DEFAULT_OPENCV_THREADS
    for key in SUPPORTED_RUNTIME_FIELDS:
        if key in raw:
            value = raw[key]
            if type(value) is not int or value < 1:
                raise ValueError(f"runtime config {key} must be a positive integer")
            settings[key] = value
    return {
        "path": str(path), "sha256": _digest(path), "applied": True,
        "settings": settings, "metadata_only": [],
        "opencv_threads": settings.get("opencv_threads", DEFAULT_OPENCV_THREADS),
    }


def configure_torch_runtime(*, torch_threads=4, torch_interop_threads=1,
                            opencv_threads=None):
    """Set torch/OpenCV threads once per process; repeated calls with same interop are safe."""
    global _INTEROP_CONFIGURED, _CURRENT_THREADS, _CURRENT_OPENCV_THREADS
    if type(torch_threads) is not int or torch_threads < 1:
        raise ValueError("torch_threads must be a positive integer")
    if type(torch_interop_threads) is not int or torch_interop_threads < 1:
        raise ValueError("torch_interop_threads must be a positive integer")
    if opencv_threads is None:
        opencv_threads = DEFAULT_OPENCV_THREADS
    if type(opencv_threads) is not int or opencv_threads < 1:
        raise ValueError("opencv_threads must be a positive integer")
    with _RUNTIME_LOCK:
        if _INTEROP_CONFIGURED is None:
            torch.set_num_interop_threads(torch_interop_threads)
            _INTEROP_CONFIGURED = torch_interop_threads
        elif torch_interop_threads != _INTEROP_CONFIGURED:
            raise ValueError(
                f"torch_interop_threads already configured as {_INTEROP_CONFIGURED}; "
                f"cannot change to {torch_interop_threads} after process start")
        torch.set_num_threads(torch_threads)
        cv2.setNumThreads(opencv_threads)
        _CURRENT_THREADS = torch_threads
        _CURRENT_OPENCV_THREADS = int(cv2.getNumThreads())
    return {"torch_threads": int(torch.get_num_threads()),
            "torch_interop_threads": int(_INTEROP_CONFIGURED),
            "opencv_threads": int(cv2.getNumThreads())}


def runtime_identity():
    """Return actual runtime environment and thread state used for identity binding."""
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "opencv": cv2.__version__,
        "device": "cpu",
        "tensor_dtype": "float32",
        "torch_threads": int(torch.get_num_threads()),
        "torch_interop_threads": int(torch.get_num_interop_threads()),
        "opencv_threads": int(cv2.getNumThreads()),
        "torch_default_dtype": str(torch.get_default_dtype()),
        "torch_initial_seed": int(torch.initial_seed()),
        "python_hash_seed": os.environ.get("PYTHONHASHSEED"),
        "random_policy": "deterministic eval/no stochastic operations; no global RNG reseed in inference",
    }


def apply_runtime_config(config_path=None):
    config = read_runtime_config(config_path)
    settings = dict(config["settings"])
    opencv_threads = settings.pop("opencv_threads", DEFAULT_OPENCV_THREADS)
    applied = configure_torch_runtime(opencv_threads=opencv_threads, **settings)
    config["applied_threads"] = applied
    config["runtime_identity"] = runtime_identity()
    return config
