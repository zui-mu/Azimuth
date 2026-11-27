"""Parse version-1 interaction sketches without changing the supplied observations."""

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from functools import cache
import json
import math
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator, ValidationError


SCHEMA_PATH = Path(__file__).with_name("interaction_sketch.schema.json")
Point3 = tuple[float, float, float]
Record = dict[str, Any]


class SketchValidationError(ValueError):
    """The sketch violates the JSON schema or a consistency check."""


@dataclass(frozen=True)
class CadBinding:
    """Trusted original asset digest and named region predicates.

    Each predicate takes an XYZ point in furniture-frame meters and returns
    whether it lies on that region. It owns the geometric tolerance.
    """

    asset_sha256: str
    regions: Mapping[str, Callable[[Point3], bool]]


@cache
def _validator() -> Draft202012Validator:
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    Draft202012Validator.check_schema(schema)
    return Draft202012Validator(schema)


def _unique_ids(rows: Iterable[Record], key: str, label: str) -> set[str]:
    found = set()
    for row in rows:
        value = row[key]
        if value in found:
            raise SketchValidationError(f"Duplicate {label} {value!r}")
        found.add(value)
    return found


def _require_finite(values: Iterable[float], context: str) -> None:
    try:
        valid = all(math.isfinite(value) for value in values)
    except OverflowError:
        valid = False
    if not valid:
        raise SketchValidationError(f"{context} must contain finite numbers")


def _validate_observations(record: Record) -> None:
    views = _unique_ids(record["views"], "view_id", "view ID")
    for hypothesis in record["hypotheses"]:
        poses = hypothesis.get("pose_observations", ())
        for observation in (*hypothesis["contacts"], *poses, *hypothesis.get("limb_semantics", ())):
            if observation["view_id"] not in views:
                raise SketchValidationError(f"Unknown view ID {observation['view_id']!r}")
            if "confidence" in observation:
                _require_finite((observation["confidence"],), "confidence")
        for pose in poses:
            direction = pose["direction_xy"]
            _require_finite(direction, "direction_xy")
            if not math.isclose(math.hypot(*direction), 1., rel_tol=0., abs_tol=1e-6):
                raise SketchValidationError("direction_xy must be an image-space unit vector")


def _validate_cad(record: Record, binding: CadBinding | None) -> None:
    if binding is not None and record["asset_sha256"] != binding.asset_sha256:
        raise SketchValidationError("CAD binding digest mismatch")
    for hypothesis in record["hypotheses"]:
        for contact in hypothesis["contacts"]:
            region_id = contact["region_id"]
            if binding is not None and region_id not in binding.regions:
                raise SketchValidationError(f"Unknown CAD region ID {region_id!r}")
            if "target_xyz_m" in contact:
                x, y, z = contact["target_xyz_m"]
                point = (x, y, z)
                _require_finite(point, "target_xyz_m")
                if binding is not None and not binding.regions[region_id](point):
                    raise SketchValidationError(f"target_xyz_m {point!r} lies outside CAD region {region_id!r}")


def validate_sketch(record: Record, *, cad_binding: CadBinding | None = None) -> Record:
    """Return the supplied record after validation.

    Hypotheses are exclusive alternatives, kept in input order. CAD records
    receive structural checks without a binding and geometry checks with it.
    """
    try:
        _validator().validate(record)
    except ValidationError as error:
        raise SketchValidationError(f"{error.json_path}: {error.message}") from error
    _unique_ids(record["hypotheses"], "id", "hypothesis ID")
    if record["record_kind"] == "image_observation":
        _validate_observations(record)
    else:
        _validate_cad(record, cad_binding)
    return record


def _reject_constant(value: str) -> None:
    raise SketchValidationError(f"Invalid JSON number {value}")


def _strict_object(pairs: list[tuple[str, Any]]) -> Record:
    result = {}
    for key, value in pairs:
        if key in result:
            raise SketchValidationError(f"Duplicate JSON key {key!r}")
        result[key] = value
    return result


def load_sketch(path: str | Path, *, cad_binding: CadBinding | None = None) -> Record:
    """Read and validate a UTF-8 sketch file; accept UTF-8 BOMs."""
    try:
        record = json.loads(Path(path).read_text(encoding="utf-8-sig"),
                            parse_constant=_reject_constant, object_pairs_hook=_strict_object)
    except (json.JSONDecodeError, UnicodeDecodeError) as error:
        raise SketchValidationError(f"Invalid sketch JSON: {error}") from error
    return validate_sketch(record, cad_binding=cad_binding)
