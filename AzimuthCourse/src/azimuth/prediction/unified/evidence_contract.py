"""Validate Unified v1 cues and bind a cache entry to a registered RGB triplet."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import pickle
from types import MappingProxyType

import torch

from ._core.contact_data import EVIDENCE, load_inputs, read_triplet
from .manifest import PACKAGE, digest
from azimuth.core.assets import asset_hash

CACHE_SCHEMA = "azimuth.unified_v1.evidence"
CACHE_VERSION = 1
FRONTEND_VERSION = "unified-v1-dwpose-local/1"
FRONTEND_ASSETS = ("config.json", "dw-ll_ucoco_384.onnx", "local.pt",
                   "local_constants.json", "yolox_l.onnx")
FIELD_GROUPS = {value: (mask, f"{mask.removesuffix('_valid')}_confidence", shape)
                for value, (_, mask, shape) in EVIDENCE.items()}
FIELDS = {name for value, (mask, confidence, _) in FIELD_GROUPS.items()
          for name in (value, mask, confidence)}


def _json_digest(value):
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return sha256(encoded.encode("utf-8")).hexdigest()


ASSET_IDS = {
    "config.json": "unified.config",
    "dw-ll_ucoco_384.onnx": "unified.dwpose",
    "local.pt": "unified.local",
    "local_constants.json": "unified.local_constants",
    "yolox_l.onnx": "unified.yolox_l",
}


def _frontend_assets():
    return {name: asset_hash(ASSET_IDS[name]) for name in FRONTEND_ASSETS}


def verify_frontend_assets(assets):
    """Check the pinned frontend assets by logical ID/hash in either asset layout."""
    if hasattr(assets, "path") and callable(assets.path):
        paths = {name: Path(assets.path(name)) for name in FRONTEND_ASSETS}
    else:
        attr = {
            "config.json": "config", "dw-ll_ucoco_384.onnx": "dwpose",
            "local.pt": "local", "local_constants.json": "local_constants",
            "yolox_l.onnx": "yolox",
        }
        paths = {
            name: (Path(getattr(assets, attr[name])) if hasattr(assets, attr[name])
                   else Path(assets) / name)
            for name in FRONTEND_ASSETS
        }
    for name, expected in _frontend_assets().items():
        path = paths[name]
        if not path.is_file() or digest(path) != expected:
            raise ValueError(f"Unified v1 frontend asset verification failed for {path}")


def input_identity(triplet):
    identity = {
        "camera_ids": list(triplet.camera_ids),
        "rgb_sha256": [sha256(data).hexdigest() for data in triplet.rgb_bytes],
        "cameras_sha256": _json_digest(triplet.records),
        "registration_sha256": _json_digest(triplet.world.tolist()),
        "cad_sha256": _json_digest(triplet.asset),
        "calibration_bank": triplet.bank,
        "frontend_version": FRONTEND_VERSION,
        "frontend_assets_sha256": _frontend_assets(),
    }
    return {**identity, "fingerprint": _json_digest(identity)}


def evidence_fingerprint(views, furniture, camera_ids=None):
    """Identify the ordered and validated RGB, camera, registration, CAD and frontend inputs."""
    triplet = read_triplet(views, furniture, camera_ids)
    load_inputs(triplet)
    return input_identity(triplet)["fingerprint"]


def _tensor(evidence, name, shape, dtype):
    value = evidence[name]
    if (not isinstance(value, torch.Tensor) or value.device.type != "cpu" or
            value.layout != torch.strided or value.is_nested or value.shape != shape or
            value.dtype != dtype):
        raise ValueError(f"Evidence field {name} must be a CPU {dtype} tensor with shape {shape}")
    return value


def validate_evidence(evidence):
    """Require the exact unbatched evidence schema without coercing or replacing values."""
    if not isinstance(evidence, Mapping) or set(evidence) != FIELDS:
        raise ValueError("Evidence must contain exactly the Unified v1 value, validity and confidence fields")
    for name, (mask_name, confidence_name, shape) in FIELD_GROUPS.items():
        leading_shape = shape[:-1]
        values = _tensor(evidence, name, shape, torch.float32)
        valid = _tensor(evidence, mask_name, leading_shape, torch.bool)
        confidence = _tensor(evidence, confidence_name, leading_shape, torch.float32)
        if not torch.isfinite(values).all():
            raise ValueError(f"Evidence field {name} must be finite")
        if not torch.isfinite(confidence).all() or not ((0 <= confidence) & (confidence <= 1)).all():
            raise ValueError(f"Evidence field {confidence_name} must be finite and within [0, 1]")
        invalid = ~valid.unsqueeze(-1) if shape else ~valid
        if (values.masked_select(invalid) != 0).any() or (confidence.masked_select(~valid) != 0).any():
            raise ValueError(f"Evidence field {mask_name} requires zero values and confidence when invalid")


def evidence_digest(evidence):
    hasher = sha256()
    for name in sorted(FIELDS):
        tensor = evidence[name].detach().numpy()
        hasher.update(name.encode("ascii") + b"\0")
        hasher.update(tensor.astype(tensor.dtype.newbyteorder("<"), copy=False).tobytes())
    return hasher.hexdigest()


@dataclass(frozen=True, slots=True, eq=False)
class BoundEvidence(Mapping):
    """A cache entry retaining the source and content digests checked by file inference."""

    source_fingerprint: str
    payload_sha256: str
    cache_key: str | None
    _fields: Mapping = field(repr=False)

    def __getitem__(self, name):
        return self._fields[name]

    def __iter__(self):
        return iter(self._fields)

    def __len__(self):
        return len(self._fields)

    def check(self, expected_fingerprint):
        if self.source_fingerprint != expected_fingerprint:
            raise ValueError("Evidence cache fingerprint does not match the ordered registered inputs. "
                             "Regenerate it or omit --cache to recalculate from RGB.")
        validate_evidence(self)
        if evidence_digest(self) != self.payload_sha256:
            raise ValueError("Evidence cache payload SHA-256 does not match its tensors")


def _is_digest(value):
    return (isinstance(value, str) and len(value) == 64 and
            all(character in "0123456789abcdef" for character in value))


def _is_key(value):
    return value is None or isinstance(value, str) and bool(value.strip())


def load_evidence_cache(path, key=None, *, expected_fingerprint=None):
    """Load the selected versioned entry and optionally compare the source immediately."""
    if not _is_key(key):
        raise ValueError("Evidence cache key must be a nonempty string")
    if expected_fingerprint is not None and not _is_digest(expected_fingerprint):
        raise ValueError("Expected evidence fingerprint must be a lowercase SHA-256 digest")
    try:
        with Path(path).open("rb") as stream:
            saved = torch.load(stream, map_location="cpu", weights_only=True)
    except (OSError, RuntimeError, pickle.UnpicklingError, EOFError) as exc:
        raise ValueError(f"Unable to read Unified v1 evidence cache at {path}") from exc
    if (not isinstance(saved, dict) or saved.get("schema") != CACHE_SCHEMA or
            type(saved.get("schema_version")) is not int or saved["schema_version"] != CACHE_VERSION):
        raise ValueError("Evidence cache lacks the supported source-binding schema. "
                         "Regenerate it or omit --cache to recalculate from RGB.")
    entries = saved.get("entries")
    if (set(saved) != {"schema", "schema_version", "entries"} or
            not isinstance(entries, dict) or not entries or
            not all(_is_key(name) for name in entries) or None in entries and len(entries) != 1):
        raise ValueError("Invalid Unified v1 evidence cache entries")
    if key is None:
        if len(entries) != 1:
            raise ValueError("A multicase evidence cache requires --cache-key")
        key, = entries
    if key not in entries:
        raise ValueError(f"Evidence cache has no entry for key {key!r}")
    entry = entries[key]
    if (not isinstance(entry, dict) or set(entry) != {"source_fingerprint", "payload_sha256", "evidence"} or
            not _is_digest(entry["source_fingerprint"]) or not _is_digest(entry["payload_sha256"]) or
            not isinstance(entry["evidence"], dict)):
        raise ValueError(f"Invalid Unified v1 evidence cache entry for key {key!r}")
    bound = BoundEvidence(entry["source_fingerprint"], entry["payload_sha256"], key,
                          MappingProxyType(entry["evidence"]))
    bound.check(bound.source_fingerprint if expected_fingerprint is None else expected_fingerprint)
    return bound


def save_evidence_cache(path, evidence, fingerprint, key=None):
    """Write one source-bound entry to a new file."""
    if not _is_digest(fingerprint):
        raise ValueError("Evidence fingerprint must be a lowercase SHA-256 digest")
    if not _is_key(key):
        raise ValueError("Evidence cache key must be a nonempty string")
    if isinstance(evidence, BoundEvidence):
        evidence.check(fingerprint)
    validate_evidence(evidence)
    fields = {name: value.detach().contiguous().clone() for name, value in evidence.items()}
    entry = dict(source_fingerprint=fingerprint, payload_sha256=evidence_digest(fields), evidence=fields)
    payload = dict(schema=CACHE_SCHEMA, schema_version=CACHE_VERSION, entries={key: entry})
    buffer = BytesIO()
    torch.save(payload, buffer)
    with Path(path).open("xb") as stream:
        stream.write(buffer.getbuffer())
