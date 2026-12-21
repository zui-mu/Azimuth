"""Trusted task inputs are separate from the candidate pose archive."""
from hashlib import sha256
import json


def _unique(pairs):
    if len(dict(pairs)) != len(pairs):
        raise ValueError("Duplicate intent key")
    return dict(pairs)


def bind(raw, expected, furniture_id, template_sha256, mesh_digest, surfaces_digest):
    """Return immutable pinned bytes. Never accept caller-defined samples or check subsets."""
    if not isinstance(raw, bytes) or sha256(raw).hexdigest() != expected:
        raise ValueError("Independent intent digest required")
    doc = json.loads(raw.decode("utf8"), object_pairs_hook=_unique)
    fields = {"schema", "policy", "source", "task", "furniture", "template", "cad", "surfaces", "relations"}
    if (not isinstance(doc, dict) or set(doc) != fields or doc["schema"] != "azimuth.intent/1"
            or doc["policy"] != "static/1" or doc["source"] not in ("user", "task", "hypothesis", "reference")
            or doc["furniture"] != furniture_id or doc["template"] != template_sha256
            or doc["surfaces"] != surfaces_digest or doc["cad"] != mesh_digest
            or not isinstance(doc["task"], str) or not doc["task"].strip()
            or not isinstance(doc["relations"], list) or not doc["relations"]):
        raise ValueError("Invalid task identity")
    required = {"body_part", "target_object", "target_surface", "role"}
    for row in doc["relations"]:
        if (not isinstance(row, dict) or not required <= row.keys() <= required | {"minimum_load"}
                or not all(isinstance(row[k], str) and row[k].strip() for k in required)):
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
    return raw, expected
