"""Validation for the metric CAD objects shared by both research stages."""

from math import isclose

from numpy import float32


_TOP_TOLERANCE_M = 1e-6
# The model consumes these coordinates as float32 features.
_MAX_FLOAT32 = float.fromhex("0x1.fffffep+127")
_ARMREST_NAMES = {"left": "armrest_left", "right": "armrest_right"}


def _metres(value, field):
    if type(value) not in (int, float) or not -_MAX_FLOAT32 <= value <= _MAX_FLOAT32:
        raise ValueError(f"CAD {field} must be a finite number in metres")
    return value


def _coordinates(values, length, field):
    if not isinstance(values, list) or len(values) != length:
        raise ValueError(f"CAD {field} must contain {length} coordinates in metres")
    return tuple(_metres(value, field) for value in values)


def _increasing_float32(low, high):
    return float32(low) < float32(high)


def _top(value, field):
    if not isinstance(value, dict):
        raise ValueError(f"CAD {field} must describe a support surface")
    ranges = []
    for axis in ("x", "y"):
        bounds = _coordinates(value.get(axis), 2, f"{field}.{axis}")
        if not _increasing_float32(*bounds):
            raise ValueError(f"CAD {field}.{axis} must be strictly increasing in float32")
        ranges.append(bounds)
    return (*ranges, _metres(value.get("z"), f"{field}.z"))


def _collision_boxes(values):
    if not isinstance(values, list) or not values:
        raise ValueError("CAD collision_boxes must be a nonempty list")
    boxes = {}
    for index, box in enumerate(values):
        field = f"collision_boxes[{index}]"
        if not isinstance(box, dict):
            raise ValueError(f"CAD {field} must be an object")
        name = box.get("name")
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"CAD {field}.name must be nonempty")
        key = name.casefold()
        if key in boxes:
            raise ValueError(f"CAD {field}.name duplicates {name}")
        if (key.startswith("armrest_") or key.endswith("_armrest")) and name not in _ARMREST_NAMES.values():
            raise ValueError(f"CAD armrest component {name} must use armrest_left or armrest_right")
        low = _coordinates(box.get("min"), 3, f"{field}.min")
        high = _coordinates(box.get("max"), 3, f"{field}.max")
        if any(not _increasing_float32(a, b) for a, b in zip(low, high, strict=True)):
            raise ValueError(f"CAD {field} must have strictly positive extent on every axis in float32")
        boxes[key] = (low, high)
    return boxes


def validate_cad(asset) -> None:
    """Validate metric support and collision geometry without changing the asset."""
    if not isinstance(asset, dict):
        raise ValueError("CAD must be an object")
    if asset.get("units") != "m":
        raise ValueError('CAD units must be "m"')

    floor_z = _metres(asset.get("floor_z"), "floor_z")
    _, _, seat_z = _top(asset.get("seat_contact"), "seat_contact")
    if not _increasing_float32(floor_z, seat_z):
        raise ValueError("CAD seat_contact.z must be above floor_z in float32")
    boxes = _collision_boxes(asset.get("collision_boxes"))

    armrests = asset.get("armrests", {})
    if not isinstance(armrests, dict) or armrests.keys() - _ARMREST_NAMES.keys():
        raise ValueError("CAD armrests must map left or right to support surfaces")
    for side, name in _ARMREST_NAMES.items():
        if (side in armrests) != (name in boxes):
            raise ValueError(f"CAD {name} requires both a collision box and an armrests.{side} surface")
        if side not in armrests:
            continue
        x, y, z = _top(armrests[side], f"armrests.{side}")
        low, high = boxes[name]
        actual_top = (x, y, (z,))
        expected_top = ((low[0], high[0]), (low[1], high[1]), (high[2],))
        for axis, actual, expected in zip("xyz", actual_top, expected_top, strict=True):
            if any(
                not isclose(a, b, rel_tol=0.0, abs_tol=_TOP_TOLERANCE_M)
                for a, b in zip(actual, expected, strict=True)
            ):
                raise ValueError(f"CAD armrests.{side}.{axis} must agree with the top of {name}")
