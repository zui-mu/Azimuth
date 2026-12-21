"""Wire format for pinned azimuth.intent/1 data. No geometry or authorization."""
from hashlib import sha256
import json
from typing import NamedTuple


class BoundIntent(NamedTuple):
    raw: bytes
    digest: str
    furniture: str
    template: str
    cad: str
    surfaces: str


def _nonfinite(value):
    raise ValueError("Nonfinite intent value")


def _identifier(value):
    return type(value) is str and bool(value) and value.isprintable() and value == value.strip()


def _unique(pairs):
    if len(dict(pairs)) != len(pairs):
        raise ValueError("Duplicate intent key")
    return dict(pairs)


def declaration(record):
    """Validate even directly constructed records. Return a fresh private parse."""
    if type(record) is not BoundIntent:
        raise ValueError("Bound interaction record required")
    raw, expected, furniture_id, template_sha256, mesh_digest, surfaces_digest = record
    if (type(raw) is not bytes or not all(map(_identifier, record[1:]))
            or furniture_id in ("body", "ground") or sha256(raw).hexdigest() != expected):
        raise ValueError("Invalid independent intent binding")
    doc = json.loads(raw.decode("utf8"), object_pairs_hook=_unique, parse_constant=_nonfinite)
    fields = {"schema", "policy", "source", "task", "furniture", "template", "cad", "surfaces", "relations"}
    if (not isinstance(doc, dict) or set(doc) != fields or doc["schema"] != "azimuth.intent/1"
            or doc["policy"] != "static/1" or doc["source"] not in ("user", "task", "hypothesis", "reference")
            or doc["furniture"] != furniture_id or doc["template"] != template_sha256
            or doc["surfaces"] != surfaces_digest or doc["cad"] != mesh_digest
            or not _identifier(doc["task"])
            or not isinstance(doc["relations"], list) or not doc["relations"]):
        raise ValueError("Invalid task identity")

    for row in doc["relations"]:
        validate_relation(row, furniture_id)
    return doc


def validate_relation(row, furniture_id):
    """A skin site is named by the caller, never supplied as a set of indices."""
    required = {"body_part", "target_object", "target_surface", "role"}
    if (not isinstance(row, dict) or not required <= row.keys() <= required | {"minimum_load"}
            or not all(_identifier(row[k]) for k in required)):
        raise ValueError("Invalid relation")
    role, target = row["role"], row["target_object"]
    load = row.get("minimum_load", .01)
    if (role not in ("support", "load", "touch", "incidental", "clearance", "forbidden",
                     "hover", "free", "proximity", "unknown", "allowed")
            or target not in ("ground", furniture_id, "body")
            or (row["target_surface"] == "ground") != (target == "ground")
            or type(load) not in (int, float) or not .01 <= load <= 1
            or ("minimum_load" in row and role not in ("support", "load"))):
        raise ValueError("Invalid role, object or load")
