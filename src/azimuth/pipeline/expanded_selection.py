"""Decision-chain validation and frozen expanded model selection orchestration."""

import hashlib
import json
from pathlib import Path

from azimuth.reconstruction.model_loading import load_expanded_checkpoint


def _digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def validate_decision_binding(assets):
    outcome = assets.read_json_role("expanded_outcome")
    decision_path = assets.path_role("expanded_decision")
    if _digest(decision_path) != outcome.get("decision_sha256"):
        raise ValueError("The validated model decision has changed")
    decision = _read_json(decision_path)
    if decision.get("selected") != "expanded":
        raise ValueError(f"Frozen expanded decision selected unexpected mode: {decision.get('selected')!r}")
    if outcome.get("recommended") != "expanded" or outcome.get("selected") != "expanded":
        raise ValueError(f"Verified expanded outcome selection is required: recommended={outcome.get('recommended')!r} selected={outcome.get('selected')!r}")
    return outcome


def load_model(name, assets):
    if name != "expanded":
        raise ValueError(f"Unsupported model selection for the optimized expanded runtime: {name!r}")
    return load_expanded_checkpoint(
        training_manifest_path=assets.path_role("expanded_training"),
        weights_path=assets.path_role("expanded_weights"),
        geometry_decision_path=assets.path_role("geometry_decision"),
        geometry_training_path=assets.path_role("geometry_training"),
        encoder_path=assets.path_role("upper_encoder"),
        lower_encoder_path=assets.path_role("lower_encoder"),
    )
