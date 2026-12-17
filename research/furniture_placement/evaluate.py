"""Versioned placement plan, independent forward receipts and mirror selection."""
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from hashlib import sha256
import json
import math
from pathlib import Path
import time

import numpy as np

from . import thresholds as th
from .generator import Budget, array_hash, run
from .signature import CONTACT_VERSION
from .verifier import forward_mesh, verify

CLASSES = tuple(s["id"] for s in th.SPECS)
VERSIONS = dict(registry_schema="azimuth.placement_registry/2", generator_version="placement/2",
                verifier_version="placement-r1b/2", contact_version=CONTACT_VERSION,
                thresholds_version=th.THRESHOLDS_VERSION)


def _digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


@dataclass(frozen=True)
class Plan:
    seeds: tuple = (2026, 2027)
    holdout_specs: tuple = ("touch_back",)
    steps: int = 400
    mode: str = "geometry_only"
    objective: str = "finite"
    sampling_seed: int = 2026
    pose_lr: float = .004
    translation_lr: float = .01
    samples_per_region: int = 64
    anchor_deg: float = 1.
    anchor_m: float = .010
    grad_clip: float = 50.

    def __post_init__(self):
        if self.mode not in ("geometry_only", "reference_seed_diagnostic"):
            raise ValueError("Unknown initialization")
        if self.objective != "finite" and (self.mode, self.objective) != ("reference_seed_diagnostic", "legacy"):
            raise ValueError("Legacy targets require explicit diagnostic mode")
        if self.holdout_specs != ("touch_back",) or not self.seeds or len(set(self.seeds)) != len(self.seeds):
            raise ValueError("Invalid holdout or run identities")
        if any(type(x) is not int or x < 0 for x in (*self.seeds, self.sampling_seed, self.steps,
                                                       self.samples_per_region)):
            raise ValueError("Expected nonnegative integer seeds and budgets")
        if not self.samples_per_region or self.steps > 400:
            raise ValueError("Invalid placement budget")
        for x in (self.pose_lr, self.translation_lr, self.anchor_deg, self.anchor_m, self.grad_clip):
            if type(x) not in (int, float) or not math.isfinite(x) or x <= 0:
                raise ValueError("Invalid optimizer setting")

    def budget(self, seed):
        return Budget(seed=seed, **{k: getattr(self, k) for k in vars(Budget()) if k != "seed"})

    def document(self):
        return dict(schema="azimuth.placement_plan/2", class_ids=list(CLASSES), **VERSIONS,
                    **{k: list(v) if isinstance(v, tuple) else v for k, v in asdict(self).items()})

    @classmethod
    def load(cls, path):
        saved = json.loads(Path(path).read_bytes())
        if not isinstance(saved, dict) or set(saved) != set(cls().document()):
            raise ValueError("Missing or unknown plan fields")
        values = {k: saved[k] for k in vars(cls())}
        for k in ("seeds", "holdout_specs"):
            if not isinstance(values[k], list):
                raise ValueError("Invalid list in plan")
            values[k] = tuple(values[k])
        out = cls(**values)
        if saved != out.document():
            raise ValueError("Mismatched class list, schema or algorithm version")
        return out

    def save(self, path):
        Path(path).write_text(json.dumps(self.document(), indent=2) + "\n", encoding="utf-8")


def _record(result, spec, budget, identity, elapsed, body, furniture, limits):
    trace = result.trace
    q, t = result.pose, result.translation
    if trace["budget"] != vars(budget) or not (np.isfinite(q).all() and np.isfinite(t).all()):
        raise ValueError("Inconsistent execution receipt")
    verdict = verify(q, t, body, furniture, limits, spec)
    if verdict.ok != result.accepted or verdict.report != result.report:
        raise RuntimeError("Independent forward verification mismatch")
    mesh, _ = forward_mesh(body, q, t)
    return dict(**identity, spec_id=spec["id"], seed=budget.seed, budget=asdict(budget),
                actual_budget=asdict(budget), sampling_seed=budget.sampling_seed,
                actual_steps=trace["actual_steps"], accepted_at_initialization=trace["accepted_at_initialization"],
                initialization_source=trace["initialization_source"], elapsed_time=elapsed,
                initial_pose_sha256=array_hash(trace["initial_pose"]),
                initial_translation_sha256=array_hash(trace["initial_translation"]),
                final_pose_sha256=array_hash(q), final_translation_sha256=array_hash(t),
                final_mesh_sha256=array_hash(mesh), pose=q.tolist(), translation=t.tolist(),
                signature=verdict.report["signature"], mirror_class=verdict.report["mirror_class"],
                verifier_report=verdict.report, accepted=verdict.ok, reasons=list(verdict.reasons), trace=trace)


def _representatives(records):
    chosen = {}
    for r in records:
        if r["accepted"]:
            key = json.dumps(r["mirror_class"], sort_keys=True)
            if key in chosen:
                chosen[key]["duplicates"] += 1
            else:
                chosen[key] = dict(r, duplicates=0)
    return list(chosen.values())


def run_plan(plan, body, furniture, limits, seeds, template_path, command, *, limits_path, on_record=None):
    if (seeds is None) != (plan.mode == "geometry_only"):
        raise ValueError("Reference input inconsistent with plan")
    paths = dict(furniture_asset=furniture.cad_path, regions_asset=furniture.regions_path,
                 body_template=template_path, joint_limits=limits_path)
    if seeds is not None:
        paths["reference"] = seeds.path
    hashes = {k: _digest(p) for k, p in paths.items()}
    if seeds is not None and hashes["reference"] != seeds.sha256:
        raise ValueError("Reference asset changed")
    identity = dict(**VERSIONS, initialization_mode=plan.mode, objective=plan.objective,
                    input_asset_hashes=hashes, input_paths={k: str(Path(p).resolve()) for k, p in paths.items()},
                    **{k + "_sha256": v for k, v in hashes.items()}, executed_command=command,
                    command=command, utc=datetime.now(timezone.utc).isoformat())
    records = []
    for spec in th.SPECS:
        for seed in plan.seeds:
            budget = plan.budget(seed)
            start = time.perf_counter()
            result = run(spec, body, furniture, limits, seeds, budget=budget,
                         mode=plan.mode, objective=plan.objective)
            row = _record(result, spec, budget, identity, time.perf_counter() - start, body, furniture, limits)
            records.append(row)
            if on_record:
                on_record(row)
    return dict(**VERSIONS, identity=identity, plan=plan.document(), records=records,
                representatives=_representatives(records))


def load_registry(path):
    data = json.loads(Path(path).read_bytes())
    if data.get("registry_schema") not in (None, VERSIONS["registry_schema"]):
        raise ValueError("Unknown registry schema")
    if not {"records", "identity", "representatives", "plan"} <= data.keys():
        raise ValueError("Incomplete registry")
    return data


def summarize(registry):
    records = registry["records"]
    accepted = [r for r in records if r["accepted"]]
    per_class = {}
    for name in CLASSES:
        rows = [r for r in records if r["spec_id"] == name]
        per_class[name] = dict(runs=len(rows), accepted=sum(r["accepted"] for r in rows),
                               holdout=name in registry["plan"]["holdout_specs"],
                               reasons=sorted({x.split(":")[0] for r in rows for x in r["reasons"]}))
    versioned = registry.get("registry_schema") == VERSIONS["registry_schema"]
    mode = registry["identity"]["initialization_mode"] if versioned else "historical_diagnostic"
    direct = sum(r.get("accepted_at_initialization", r["trace"].get("accepted") == "seed") for r in accepted)
    return dict(initialization_mode=mode, runs=len(records), accepted=len(accepted),
                acceptance_rate=len(accepted)/max(len(records), 1), per_class=per_class,
                direct=direct, repaired=len(accepted)-direct, failed=len(records)-len(accepted),
                independent_runs=len(records) if mode == "geometry_only" else 0,
                independent_accepted=len(accepted) if mode == "geometry_only" else 0,
                mirror_classes=len(registry["representatives"]),
                thresholds_version=registry["identity"]["thresholds_version"])
