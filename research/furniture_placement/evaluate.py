"""Batch one run over every class and seed, then write the registry and report.

Nothing here decides acceptance: each verdict comes from `verifier.verify`. This
module only runs, records, deduplicates and summarizes.
"""

from dataclasses import dataclass, field
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from . import thresholds as th
from .generator import Budget, Result, Seeds, run


def _digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


@dataclass(frozen=True)
class Plan:
    """Pre-registered before any run: what enters the registry and what is held out."""

    seeds: tuple = (2026, 2027)
    holdout_specs: tuple = ("touch_back",)
    steps: int = 400

    @classmethod
    def load(cls, path):
        saved = json.loads(Path(path).read_text(encoding="utf-8"))
        if saved.get("schema") != "azimuth.placement_plan/1":
            raise ValueError("Unexpected plan schema")
        return cls(tuple(saved["seeds"]), tuple(saved["holdout_specs"]), int(saved["steps"]))

    def save(self, path):
        Path(path).write_text(json.dumps({
            "schema": "azimuth.placement_plan/1",
            "seeds": list(self.seeds),
            "holdout_specs": list(self.holdout_specs),
            "steps": self.steps,
            "class_ids": [spec["id"] for spec in th.SPECS],
            "thresholds_version": th.THRESHOLDS_VERSION,
        }, indent=2) + "\n", encoding="utf-8")


def _record(result, spec_id, seed, budget):
    return {
        "spec_id": spec_id,
        "seed": seed,
        "signature": result.report["signature"] if result.report else None,
        "mirror_class": result.report["mirror_class"] if result.report else None,
        "pose": None if result.pose is None else np.asarray(result.pose).tolist(),
        "translation": None if result.translation is None else np.asarray(result.translation).tolist(),
        "budget": budget.__dict__,
        "verifier_report": result.report,
        "accepted": bool(result.accepted),
        "reasons": [] if result.accepted else list((result.reason or "").split(";")),
        "trace": result.trace,
    }


def _representatives(records):
    """One accepted representative per mirror class, first by seed order."""
    chosen, seen = [], {}
    for record in records:
        if not record["accepted"]:
            continue
        key = json.dumps(record["mirror_class"], sort_keys=True)
        if key in seen:
            seen[key]["duplicates"] += 1
            continue
        entry = dict(record)
        entry["duplicates"] = 0
        seen[key] = entry
        chosen.append(entry)
    return chosen


def run_plan(plan, body, furniture, limits, seeds, template_path, command):
    """Run every class and seed. Returns the full registry in memory."""
    budget = Budget(steps=plan.steps)
    records = []
    for spec in th.SPECS:
        for seed in plan.seeds:
            result = run(spec, body, furniture, limits, seeds,
                         budget=Budget(**{**budget.__dict__, "seed": seed}))
            records.append(_record(result, spec["id"], seed, budget))
    identity = {
        "furniture_asset_sha256": _digest(furniture.cad_path),
        "regions_asset_sha256": _digest(furniture.regions_path),
        "body_template_sha256": _digest(template_path),
        "thresholds_version": th.THRESHOLDS_VERSION,
        "command": command,
        "utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    return {"identity": identity, "plan": plan.__dict__, "records": records,
            "representatives": _representatives(records)}


def summarize(registry):
    records = registry["records"]
    accepted = [r for r in records if r["accepted"]]
    per_class = {}
    for spec in th.SPECS:
        rows = [r for r in records if r["spec_id"] == spec["id"]]
        good = [r for r in rows if r["accepted"]]
        per_class[spec["id"]] = {
            "runs": len(rows), "accepted": len(good),
            "reasons": sorted({reason.split(":")[0]
                               for row in rows for reason in row["reasons"]}),
            "holdout": spec["id"] in registry["plan"]["holdout_specs"],
        }
    return {
        "runs": len(records),
        "accepted": len(accepted),
        "acceptance_rate": round(len(accepted) / max(len(records), 1), 4),
        "per_class": per_class,
        "mirror_classes": len(registry["representatives"]),
        "thresholds_version": registry["identity"]["thresholds_version"],
    }
