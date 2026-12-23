"""Prepare a forward-rail run without granting permission to train."""
from datetime import datetime, timedelta, timezone
import os
import re
from pathlib import Path

import torch

from azimuth.contracts import project_root
from azimuth.core.assets import asset_path
from training.datasets.forward_rail import prepare, digest, INIT_SHA
from training.decoder_reproduction import read, save, sources, fingerprint, COURSE, STEPS
from training.training_budget import require_authorization

WEIGHTS = {"unified.local", "unified.regress900", "unified.gate_240", "unified.decoder_30",
           "smplx_neutral", "unified.config", "unified.palm_regions"}
REQUIRED = WEIGHTS | {"init", "manifest", "scope", "lower", "previous_protocol",
                      "new_train", "new_validation", "reference_probe"}


def verify_assets(assets):
    root = project_root()
    if not REQUIRED <= assets.keys() or set(assets) - REQUIRED - {"stage1"}:
        raise ValueError("Incomplete training inputs")
    paths = {}
    for name, item in assets.items():
        p = (root/item["path"]).resolve()
        if (Path(item["path"]).is_absolute() or not p.is_relative_to(root) or p.suffix not in (".json", ".pt", ".npz")
                or digest(p) != item["sha256"]
                or (name in WEIGHTS and digest(asset_path(name)) != item["sha256"])):
            raise ValueError("Asset mismatch: " + name)
        paths[name] = p
    lower = read(paths["lower"])
    history = read(paths["previous_protocol"])
    if (digest(paths["init"]) != INIT_SHA or lower["teacher"] != history["teacher"]
            or lower["short"] != history["short"] or lower["maximum"] != history["box"]["maximum_displacement_mm"]
            or set(lower["baseline"]) != {"old_validation", "new_validation"}):
        raise ValueError("Lower guard or SDF initialization mismatch")
    return paths


def validate_data(d, spec):
    root = project_root()
    if digest(d/"scoped.pt") != spec["cache"] or digest(d/"dataset.json") != spec["dataset_receipt"]:
        raise ValueError("Prepared inputs changed")
    data = read(d/"dataset.json")
    if (not data["files"] or not data["overlap"] or any(data["overlap"].values())
            or [(data[k]["rows"], data[k]["unique_poses"]) for k in ("train","validation")]
            != [(96,72),(48,36)]):
        raise ValueError("Unexpected split")
    for item, expected in data["files"].items():
        path = (root/item).resolve()
        if not path.is_relative_to(root) or digest(path) != expected:
            raise ValueError("Changed training data")


def draft(protocol, manifest, cfg, allow_last=False):
    d = protocol.parent
    if manifest is None or any((d/key).exists() for key in ("scoped.pt", "dataset.json", "authorization.json")):
        raise ValueError("Use an explicit manifest and a fresh run")
    assets = read(manifest)
    paths = verify_assets(assets)
    d.mkdir(exist_ok=True)
    data = prepare(cfg, paths["init"], paths["manifest"], paths["scope"], project_root(),
                   d/"scoped.pt", evidence=(paths["new_train"], paths["new_validation"]))
    save(d/"dataset.json", data)
    lower = read(paths["lower"])
    spec = dict(status="DRAFT", model_name="decoder", run_id=d.name, assets=assets,
                source=sources(), config=cfg, threads=4, interop=1, device="cpu",
                cache=digest(d/"scoped.pt"), dataset_receipt=digest(d/"dataset.json"),
                schedule=dict(STEPS, max_real_updates=sum(STEPS.values()), seed=cfg["seed"]),
                selection=lower["teacher"], lower=lower["contract"]["thresholds"], allow_last=allow_last)
    validate_data(d, spec)
    save(protocol, spec)


def freeze(protocol, spec):
    """An external operator supplies the new authorization and later pins the protocol."""
    run = require_authorization()
    auth_file = protocol.parent/"authorization.json"
    auth = read(auth_file)
    if (any((protocol.parent/name).exists() for name in ("probe.pt","preflight.json"))
            or spec["status"] != "DRAFT" or run != spec["run_id"] or auth_file.resolve() != auth_file
            or not auth.get("authorization_id") or auth["run_id"] != run or auth["model_name"] != "decoder"
            or auth["max_real_updates"] != sum(STEPS.values())):
        raise PermissionError("Invalid external approval")
    target = protocol.with_name("frozen.json")
    if target.exists():
        raise FileExistsError(target)
    now = datetime.now(timezone.utc)
    save(target, dict(spec, status="FROZEN", authorization=digest(auth_file),
                      training_deadline=(now+timedelta(hours=5)).isoformat(), start=now.isoformat()))


def receipt(protocol, spec, identity):
    d = protocol.parent
    paths = verify_assets(spec["assets"])
    validate_data(d, spec)
    probe = d/"probe.json"
    tests = d/"course_tests.log"
    log = tests.read_text(encoding="utf8")
    row = read(probe)
    if (not re.search(r"(?m)^Ran [1-9]\d* tests? in ", log)
            or not re.search(r"\nOK(?: \(skipped=\d+\))?\s*\Z", log)
            or row != read(paths["reference_probe"]) or row["grad_norm"] <= 0
            or len(row["grad_digest"]) != 64):
        raise ValueError("Failed tests or first gradient mismatch")
    check = torch.load(d/"probe.pt", weights_only=True, map_location="cpu")
    if (check["identity"] != identity or check["step"] != 0 or check["real_updates"] != 0
            or check["phase"] != "probe" or check["optimizer"]["state"]
            or check["config"] != spec["config"] or fingerprint(check["decoder"]) != fingerprint(
                torch.load(paths["init"], weights_only=True, map_location="cpu")["decoder"])):
        raise ValueError("Probe changed initialization or optimizer")
    aid = None
    if spec["status"] == "FROZEN":
        from training.training_budget import preflight
        auth = d/"authorization.json"
        _, _, aid, _, _ = preflight("decoder", protocol, d/"short", digest=identity["protocol"])
        if digest(auth) != spec["authorization"]:
            raise PermissionError("Changed authorization")
    if (spec["status"] not in {"FROZEN", "DRAFT"} or spec["run_id"] != d.name or spec["model_name"] != "decoder" or spec["source"] != sources()
            or identity["source"] != fingerprint(spec["source"]) or identity["protocol"] != digest(protocol)
            or identity["data"] != digest(paths["manifest"]) or identity["initializer"] != INIT_SHA
            or identity["cache"] != spec["cache"] or read(protocol) != spec
            or identity["config"] != digest(COURSE/"configs/training/target_decoder.yaml")):
        raise ValueError("Changed run identity")
    return dict(passed=True, run_id=d.name, model_name="decoder", identity=identity, updates=0,
                authorization_id=aid, tests=digest(tests), probe=digest(probe), first_exact=True,
                dataset=spec["dataset_receipt"], probe_state=digest(d/"probe.pt"))


def verify_preflight(protocol, spec, identity):
    path = protocol.parent/"preflight.json"
    if (spec["status"] != "FROZEN" or digest(path) != os.environ.get("AZIMUTH_DECODER_PREFLIGHT_SHA256")
            or read(path) != receipt(protocol, spec, identity)):
        raise PermissionError("Untrusted or stale preflight")
    return True
