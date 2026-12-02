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

    def surface(self):
        return {"axis": self.axis, "offset": self.offset, "bounds": self.bounds}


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
        components = {box["name"]: box for box in cad["collision_boxes"]}
        regions = []
        for item in annotated["regions"]:
            role, component = item["role"], item["component"]
            if role not in ROLES:
                raise ValueError(f"Unknown role {role!r}")
            # `side` is a derived human-height band beside the furniture, not a
            # face of a collision box, so it is not checked against one.
            if component is not None and role != "side":
                box = components.get(component)
                if box is None:
                    raise ValueError(f"Region {item['name']} names a missing component")
                axis = item["axis"]
                if not box["min"][axis] <= item["offset"] <= box["max"][axis]:
                    raise ValueError(f"Region {item['name']} offset is outside {component}")
            regions.append(Region(role, item["name"], component, item["axis"],
                                  float(item["offset"]), item.get("bounds")))
        if not any(region.role == "support" for region in regions):
            raise ValueError("A furniture asset needs a support region")
        return cls(cad_path, regions_path, cad, tuple(regions),
                   int(annotated.get("side_sign", 1)))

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