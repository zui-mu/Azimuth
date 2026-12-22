"""Static OBJ mesh exchange export and furniture OBJ copy."""

from __future__ import annotations

from pathlib import Path
import shutil

import numpy as np

from .scene_contract import parse_obj


def write_obj(path, vertices, faces):
    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    vertices = np.asarray(vertices, dtype=float)
    faces = np.asarray(faces, dtype=np.int64)
    lines = ["# Azimuth course static mesh export", "# units: metres; coordinates: furniture frame"]
    lines.extend(f"v {x:.9f} {y:.9f} {z:.9f}" for x, y, z in vertices)
    for face in faces:
        if len(face) == 3:
            lines.append(f"f {face[0] + 1} {face[1] + 1} {face[2] + 1}")
        elif len(face) == 4:
            lines.append(f"f {face[0] + 1} {face[1] + 1} {face[2] + 1} {face[3] + 1}")
        else:
            raise ValueError("Unsupported face arity")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def copy_furniture_obj(source, target):
    source, target = Path(source), Path(target)
    if target.exists():
        raise FileExistsError(target)
    shutil.copyfile(source, target)
    parse_obj(target)
    return target
