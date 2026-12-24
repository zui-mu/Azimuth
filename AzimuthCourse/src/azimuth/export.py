"""Write one independent course run directory without overwriting old results."""

from __future__ import annotations

from hashlib import file_digest
import json
from pathlib import Path

import numpy as np

from .contracts import ARRAY_FIELDS, validate_decision


def _digest(path: Path) -> str:
    with Path(path).open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def _save_json_new(path: Path, value):
    with path.open("x", encoding="utf-8") as destination:
        json.dump(value, destination, indent=2, ensure_ascii=False, allow_nan=False)
        destination.write("\n")


def export_run(output_dir: Path, before: dict, after: dict, faces: np.ndarray,
               decision: dict, run_record: dict, metrics: dict, *, initial=None):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)
    validate_decision(decision)
    arrays = {f"v1_{name}": before[name].numpy()
              for name in ("pose", "translation", "packed", "vertices", "joints")}
    arrays.update({f"refined_{name}": after[name].numpy()
                   for name in ("pose", "translation", "packed", "vertices", "joints")})
    arrays["faces"] = np.asarray(faces)
    if tuple(sorted(arrays)) != tuple(sorted(ARRAY_FIELDS)):
        raise ValueError("Course result must contain the eleven declared arrays")
    npz_path = output_dir / "result.npz"
    with npz_path.open("xb") as stream:
        np.savez_compressed(stream, **arrays)
    decision_path = output_dir / "decision.json"
    _save_json_new(decision_path, decision)
    run = dict(run_record)
    if initial is not None:
        from .stages import bind_stages
        bind_stages(output_dir, run['candidate'], initial)
    run["outputs"] = {
        "result.npz": {"sha256": _digest(npz_path), "bytes": npz_path.stat().st_size},
        "decision.json": {"sha256": _digest(decision_path), "bytes": decision_path.stat().st_size},
        "arrays": {name: {"shape": list(array.shape), "dtype": str(array.dtype),
                          "finite": bool(np.isfinite(array).all()) if array.dtype.kind in "fiu" else None}
                   for name, array in arrays.items()},
    }
    _save_json_new(output_dir / "run.json", run)
    _save_json_new(output_dir / "metrics.json", metrics)
    return arrays
