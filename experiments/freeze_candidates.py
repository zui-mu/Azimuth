"""Prepare disjoint input and evaluation ledgers for eight historical regressions."""
from datetime import datetime, timezone
import json
import platform
import subprocess

import numpy as np
import torch

from azimuth.adapters.assets import AssetResolver
from azimuth.pipeline.candidate_replay import (
    ROOT, REGISTRY, CONFIG, CANDIDATES, bind_input, load_candidate, registry, source_identity,
)
from azimuth.pipeline.prediction import write_once
from azimuth.pipeline.run_lock import sha256_file
from experiments.candidate_batch import arguments
from experiments.historical_inputs import STUDIES, CASES, RESULTS, history


def prepare(args):
    assets = registry(args.project)
    source = source_identity()
    pins = {k: load_candidate(assets, k)[0] for k in CANDIDATES}
    version_files = {}
    audit = AssetResolver.from_registry_file(REGISTRY, project_root=args.project, source_root=ROOT,
                                             access_policy="asset_audit")
    if audit.read_json_role("geometry_decision")["selected"] != "geometry":
        raise ValueError("Wrong Source selection")
    for candidate, (role, step, digest) in CANDIDATES.items():
        metadata = audit.resolve_role({"source": "geometry_training", "expanded": "expanded_training",
                                       "control": "research_control_training"}[candidate]).require_content_verified()
        ref = metadata.ref
        data = json.loads(metadata.path.read_bytes())
        if candidate == "source":
            if (data["weights_sha256"] != digest or data["selected_step"] != step
                    or data["encoder_sha256"] != pins[candidate]["upper_encoder"]["sha256"]
                    or data["lower_encoder_sha256"] != pins[candidate]["lower_encoder"]["sha256"]):
                raise ValueError("Geometry version mismatch")
        elif data["sha256"] != digest or data["selected_fast"]["step"] != step:
            raise ValueError("Candidate version mismatch")
        version_files[candidate] = dict(id=ref.logical_id, sha256=ref.sha256, step=step, role=role)
    ledgers = []
    for number, (split, case, style) in enumerate(CASES, 1):
        study, _ = STUDIES[split]
        base = args.project / "outputs/training" / study
        views = base / "captures" / style / "cases" / case / "views"
        inputs = bind_input(assets, views)[0]
        for candidate in CANDIDATES:
            key = f"case{number:02}_{candidate}"
            task = dict(task_id=key, case_id=case, style=style, input_identity=inputs, run_id=args.run_id,
                        source=source, candidate_id=candidate, configuration=CONFIG, assets=pins[candidate])
            ledgers.append(task)
    references, coverage = history(args.project, ledgers)
    return ledgers, references, coverage, dict(candidates=pins, versions=version_files)


def main():
    args = arguments("freeze")
    tasks, refs, coverage, candidates = prepare(args)
    d = args.directory
    protocol = dict(
        schema="azimuth.r5a/1", status="FROZEN", utc=datetime.now(timezone.utc).isoformat(),
        git=subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip(),
        source=source_identity(), scripts={p.name: sha256_file(p) for p in (ROOT / "experiments").glob("*.py")},
        input_sha256=write_once(d / "inputs.json", dict(tasks=tasks)),
        references_sha256=write_once(d / "references.json", refs), historical=RESULTS,
        coverage_sha256=write_once(d / "input_lock_coverage.json", coverage),
        candidates_sha256=write_once(d / "candidate_identity.json", candidates),
        task_ids=[t["task_id"] for t in tasks], input_groups=len(CASES), configuration=CONFIG,
        python=platform.python_version(), numpy=np.__version__, torch=torch.__version__,
        allow=["historical CPU inference and local clearance", "sealed scoring twice", "8 golden CLI"],
        deny=["training", "sealed holdout", "promotion", "render", "reference in predict", "model in score"],
        controls=["wrong camera/candidate/body/chair/reference", "partial/change/replay/duplicate",
                  "no reference or model access", "changed score fixture", "invalid weights", "no empty success"],
        historical_fields=list(next(iter(refs.values()))["historical"]["initial"]),
        comparison="Exact JSON numbers, flags, method, observations, drift and image delta. No tolerances. "
                   "Native q/t bytes on reload and golden CLI arrays exact. Missing tasks stay in denominator.",
        diagnostic="Abs22/55, Rel21, pelvis mm, root degrees, bilateral feet/seat mm, style pairs",
        physics="expanded/1 + body/1, no declared task or certification. Separate legacy and R4-E.",
        repeat="Exact except timestamps and durations", purpose="Viewed historical regression only")
    print(write_once(d / "protocol_r5a.json", protocol))


if __name__ == "__main__":
    main()
