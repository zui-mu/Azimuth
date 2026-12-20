"""Validated legacy hard-chair descriptor. Return the original numbers and ordering."""
import json
from math import isfinite
from pathlib import Path


def number(x):
    if type(x) not in (float, int) or abs(x) > 1.7976931348623157e308 or not isfinite(x):
        raise ValueError("Expected finite metric number")
    return x


def vector(values, size):
    if not isinstance(values, list) or len(values) != size:
        raise ValueError("Invalid coordinate dimension")
    return tuple(map(number, values))


def bounds(value, axes):
    if not isinstance(value, dict) or set(value) != set(axes):
        raise ValueError("Wrong tangential axes")
    result = tuple(vector(value[a], 2) for a in axes)
    if any(lo >= hi for lo, hi in result):
        raise ValueError("Invalid finite bounds")
    return result


def boxes_of(chair):
    boxes = {}
    if not isinstance(chair.get("collision_boxes"), list):
        raise ValueError("Missing collision boxes")
    for box in chair["collision_boxes"]:
        name = box.get("name") if isinstance(box, dict) else None
        if not isinstance(name, str) or not name.strip() or name in boxes:
            raise ValueError("Invalid or duplicate component")
        lo, hi = (vector(box.get(k), 3) for k in ("min", "max"))
        if any(a >= b for a, b in zip(lo, hi)):
            raise ValueError("Invalid collision box")
        boxes[name] = lo, hi
    return boxes


def load_chair(path):
    return parse_chair(json.loads(Path(path).read_text(encoding="utf-8")))


def parse_chair(chair):
    frame = {"origin": "seat top center", "+X": "sitter's right", "+Y": "chair forward", "+Z": "up"}
    if not isinstance(chair, dict) or chair.get("units") != "m" or chair.get("coordinate_system") != frame:
        raise ValueError("Expected legacy metric seat frame")
    boxes = boxes_of(chair)
    seat = chair.get("seat_contact")
    if not isinstance(seat, dict) or seat.get("component", "seat") != "seat" or "seat" not in boxes:
        raise ValueError("Missing seat or invalid component reference")
    lo, hi = boxes["seat"]
    z, floor = number(seat.get("z")), number(chair.get("floor_z"))
    if z != 0 or hi[2] != z or floor >= z or min(a[2] for a, _ in boxes.values()) != floor:
        raise ValueError("Inconsistent seat or ground height")
    for i, (a, b) in enumerate(bounds({k: seat.get(k) for k in "xy"}, "xy")):
        if a < lo[i] or b > hi[i]:
            raise ValueError("Seat exceeds component")
    return chair
