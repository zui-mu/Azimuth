"""Read an externally pinned, all-or-nothing reproduction manifest."""
import hashlib
import io
import json
import os
from pathlib import Path

import torch

from .contracts import project_root
from .core.assets import asset_path
from .prediction.unified.runtime import FORWARD_SCHEMA, _forward_identity

ROLES = {
    "local": ("unified.local", "course8_local_checkpoint_v1"),
    "regression": ("unified.regress900", "course81_regression_checkpoint_v1"),
    "gate": ("unified.gate_240", "course82_gate_checkpoint_v1"),
    "decoder": ("unified.decoder_30", FORWARD_SCHEMA),
}


def resolve_bundle(path, *, standalone=False):
    """Omit the option for packaged weights. Never fill missing roles."""
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != os.environ.get("AZIMUTH_MODEL_BUNDLE_SHA256"):
        raise ValueError("Untrusted model bundle")
    doc = json.loads(raw)
    if (doc["schema_version"] != 1 or not doc["bundle_id"] or doc["kind"] != "reproduction"
            or set(doc["models"]) != set(ROLES)):
        raise ValueError("Incomplete model bundle")
    root = project_root()
    paths = {}
    for role, (model_id, schema) in ROLES.items():
        item = doc["models"][role]
        relative = Path(item["path"])
        file = (root / relative).resolve()
        if (relative.is_absolute() or not file.is_relative_to(root) or ".." in relative.parts
                or item["role"] != role or item["model_id"] != model_id
                or item["checkpoint_type"] != schema or item["diagnostic"] is not False
                or not item["training_source"] or item["training_source"] not in relative.parts
                or file == asset_path(model_id).resolve()):
            raise ValueError(f"Invalid {role} provenance")
        if standalone:
            from .deployment import deployed
            file = deployed(item["path"])
        data = file.read_bytes()
        sha = hashlib.sha256(data).hexdigest()
        if sha != item["sha256"]:
            raise ValueError(f"Unexpected {role} digest")
        payload = torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
        step = payload["steps" if role == "gate" else "step"]
        if (payload["schema"] != schema or type(step) is not int or step <= 0
                or item["step"] != step or item["config_sha256"] != payload["config_sha256"]):
            raise ValueError(f"Wrong {role} checkpoint")
        if role == "decoder":
            proof = _forward_identity(file, payload, sha, False)
            if proof["acceptance_sha256"] != item["acceptance_sha256"]:
                raise ValueError("Wrong Decoder review")
        elif role == "gate":
            if payload["candidate_role"] != "formal_accepted" or payload["passed"] is not True:
                raise ValueError("Unaccepted Gate")
        elif role == "regression":
            if payload["selected_step"] != step or payload["passed"] is not True:
                raise ValueError("Unselected Regression")
        elif payload["best_step"] != step:
            raise ValueError("Unselected Local")
        paths[role + "_checkpoint"] = file
    return paths
