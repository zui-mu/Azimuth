"""Load the regionalised furniture asset and the frozen joint bounds."""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from azimuth.collision import REGIONS

ROLES = ("support", "back", "ground", "enclosure", "outer", "side")
AXES = {"x": 0, "y": 1, "z": 2}
JOINT_COUNT = 55


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


@dataclass(frozen=True)
class Region:
    role: str
    name: str
    component: str | None
    axis: int
    offset: float
    bounds: dict | None
    normal_sign: int = 1

    def surface(self):
        return {"axis": self.axis, "offset": self.offset, "bounds": self.bounds}


def _finite_number(value):
    return type(value) in (int, float) and np.isfinite(value)


def _region(item, boxes, floor_z):
    role, name, component = item["role"], item["name"], item["component"]
    axis, offset, bounds = item["axis"], item["offset"], item.get("bounds")
    if type(axis) is not int or axis not in AXES.values() or not _finite_number(offset):
        raise ValueError(f"Invalid plane for {name}")
    if role == "ground":
        if component is not None or axis != 2 or bounds is not None or offset != floor_z:
            raise ValueError("Invalid floor plane")
        sign = 1
    else:
        if component not in boxes:
            raise ValueError(f"Unknown component for {name}")
        box = boxes[component]
        if offset == box["max"][axis]:
            sign = 1
        elif offset == box["min"][axis]:
            sign = -1
        else:
            raise ValueError(f"{name} must lie on a component boundary")
        tangent = {key for key, index in AXES.items() if index != axis}
        if not isinstance(bounds, dict) or set(bounds) != tangent:
            raise ValueError(f"Invalid tangent axes for {name}")
        for key, interval in bounds.items():
            if (not isinstance(interval, list) or len(interval) != 2
                    or not all(map(_finite_number, interval)) or interval[0] >= interval[1]):
                raise ValueError(f"Invalid interval for {name}")
            index = AXES[key]
            if role == "side" and key == "z":
                continue  # Human-height band extends above the seat slab.
            if interval[0] < box["min"][index] or interval[1] > box["max"][index]:
                raise ValueError(f"{name} extends outside {component}")
    if "normal_sign" in item and (type(item["normal_sign"]) is not int or item["normal_sign"] != sign):
        raise ValueError(f"Inconsistent outward normal for {name}")
    return Region(role, name, component, axis, float(offset), bounds, sign)


# The v1 annotations omit explicit normals. Bind the roles used by the four
# registered classes to their named CAD faces, including the derived side band.
CHAIR_FACES = {
    "seat_top": ("support", "seat", 2, 1),
    "backrest_front": ("back", "backrest", 1, 1),
    "backrest_top": ("back", "backrest", 2, 1),
    "floor": ("ground", None, 2, 1),
    "lateral_outside": ("side", "seat", 0, None),
}


@dataclass(frozen=True)
class FurnitureAsset:
    """A CAD and its region annotation, verified against each other on load."""

    cad_path: Path
    regions_path: Path
    cad: dict
    regions: tuple
    side_sign: int

    @classmethod
    def load(cls, cad_path, regions_path):
        cad_path, regions_path = Path(cad_path), Path(regions_path)
        cad, annotated = _read(cad_path), _read(regions_path)
        if annotated.get("schema") != "azimuth.chair_regions/1":
            raise ValueError("Unexpected region annotation schema")
        if annotated["cad"] != cad_path.name:
            raise ValueError("Region annotation points at a different CAD")
        if set(annotated["roles"]) != set(ROLES):
            raise ValueError("Region roles must be the declared vocabulary")
        if annotated["floor_z"] != cad["floor_z"]:
            raise ValueError("Region annotation and CAD disagree on floor_z")
        sign = annotated.get("side_sign", 1)
        if type(sign) is not int or sign not in (-1, 1) or not _finite_number(cad["floor_z"]):
            raise ValueError("Invalid side_sign or floor height")
        boxes = {box["name"]: box for box in cad["collision_boxes"]}
        if len(boxes) != len(cad["collision_boxes"]):
            raise ValueError("Duplicate CAD component")
        for box in boxes.values():
            low, high = box["min"], box["max"]
            if (len(low) != 3 or len(high) != 3 or not all(map(_finite_number, low + high))
                    or any(a >= b for a, b in zip(low, high))):
                raise ValueError("Invalid CAD box")
        regions = tuple(_region(item, boxes, cad["floor_z"]) for item in annotated["regions"])
        if len(regions) != len(CHAIR_FACES) or {r.name for r in regions} != set(CHAIR_FACES):
            raise ValueError("Expected each registered chair region exactly once")
        for region in regions:
            role, component, axis, normal = CHAIR_FACES[region.name]
            if (region.role, region.component, region.axis, region.normal_sign) != (
                    role, component, axis, normal if normal is not None else sign):
                raise ValueError(f"Wrong component, role or direction for {region.name}")
        outer = annotated["outer_components"]
        if len(set(outer)) != len(outer) or set(outer) != set(boxes) - {"seat", "backrest"}:
            raise ValueError("Incorrect structural components")
        return cls(cad_path, regions_path, cad, regions, sign)

    def by_role(self, role):
        return tuple(region for region in self.regions if region.role == role)

    def by_name(self, name):
        for region in self.regions:
            if region.name == name:
                return region
        raise KeyError(name)

    @property
    def floor_z(self):
        return float(self.cad["floor_z"])

    def component_bounds(self):
        """Every non-contact component box, used as the collision volume."""
        contactable = {region.component for region in self.regions if region.component}
        outer = [box for box in self.cad["collision_boxes"] if box["name"] not in contactable]
        return outer

    def box(self, name):
        for box in self.cad["collision_boxes"]:
            if box["name"] == name:
                return box
        raise KeyError(name)


@dataclass(frozen=True)
class JointLimits:
    rows: tuple
    version: str
    fixed: dict

    @classmethod
    def load(cls, path):
        asset = _read(path)
        if asset.get("schema") != "azimuth.joint_limits/1":
            raise ValueError("Unexpected joint limit schema")
        rows = [None] * JOINT_COUNT
        for key, value in asset["component_limits_deg"].items():
            if "-" in key:
                first, last = (int(part) for part in key.split("-"))
                indices = range(first, last + 1)
            else:
                indices = (int(key),)
            for index in indices:
                if rows[index] is not None:
                    raise ValueError(f"joint {index} is bounded twice")
                rows[index] = {axis: tuple(value[axis][:2]) for axis in ("x", "y", "z")}
        if any(row is None for row in rows):
            raise ValueError("every joint needs bounds")
        return cls(tuple(rows), str(asset["provenance"]["date"]), dict(asset["fixed_components"]))

    def violations(self, pose_deg, margin_deg=0.0):
        """Joints outside their bounds by more than the margin, in degrees.

        A component pinned to a single value is a search constraint rather than
        an anatomical range, so deviating from it is not a limit violation.
        """
        pose_deg = np.asarray(pose_deg, dtype=float)
        if pose_deg.shape != (JOINT_COUNT, 3):
            raise ValueError("Expected a 55 x 3 pose in degrees")
        found = []
        for joint, row in enumerate(self.rows):
            for name, index in AXES.items():
                low, high = row[name]
                if low == high:
                    continue
                value = pose_deg[joint, index]
                if value < low + margin_deg:
                    found.append({"joint": joint, "axis": name, "value": round(float(value), 3),
                                  "bound": [low, high], "side": "below"})
                elif value > high - margin_deg:
                    found.append({"joint": joint, "axis": name, "value": round(float(value), 3),
                                  "bound": [low, high], "side": "above"})
        return found


def index_of(name):
    return AXES[name]


def region_vertex_ids(body, region_name):
    """Region membership for this template, derived from skinning weights."""
    from .regions import body_regions

    if region_name not in REGIONS:
        raise KeyError(f"unknown body region {region_name!r}")
    return body_regions(body)[region_name]