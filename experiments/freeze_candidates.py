"""Prepare disjoint input and evaluation ledgers for eight historical regressions."""
from datetime import datetime, timezone
import json
import platform
import subprocess

import numpy as np
import torch

from azimuth.adapters.assets import AssetResolver, resolve_project_target
from azimuth.pipeline.candidate_replay import (
    ROOT, REGISTRY, CONFIG, CANDIDATES, bind_input, load_candidate, registry, source_identity,
)
from azimuth.pipeline.prediction import identity, write_once
from azimuth.pipeline.run_lock import sha256_file
from experiments.candidate_batch import arguments

STUDIES = {
    "blind": ("combined_motion_study", "blind"),
    "devel": ("combined_motion_study", "devel"),
    "standard": ("full_body_pose_study", "examples_dev"),
    "regression": ("seated_pose_continuation", "examples"),
}
CASES = (
    ("blind", "paired_blind_06_combined_same", "plain"),
    ("blind", "paired_blind_06_combined_same", "varied"),
    ("devel", "paired_devel_04_combined_same", "plain"),
    ("devel", "paired_devel_04_combined_same", "varied"),
    ("blind", "paired_blind_06_left", "varied"),
    ("blind", "paired_blind_06_right", "varied"),
    ("standard", "full_val_03_lean", "varied"),
    ("regression", "full_acceptance_01_reach", "plain"),
)


def one(rows):
    result, = rows
    return result


def prepare(args):
    assets = registry(args.project)
    source = source_identity()
    pins = {k: load_candidate(assets, k)[0] for k in CANDIDATES}
    results = args.project / "outputs/training/combined_motion_study/results"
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
    ledgers, references, historical = [], {}, {}
    locks = {}
    for name in ("blind", "development"):
        locks.update(json.loads((results / (name + "_sha256.json")).read_bytes()))
    for number, (split, case, style) in enumerate(CASES, 1):
        study, manifest = STUDIES[split]
        base = args.project / "outputs/training" / study
        views = base / "captures" / style / "cases" / case / "views"
        inputs = bind_input(assets, views)[0]
        for filename in ["cameras.json", *(v["relative_path"] for v in inputs["views"])]:
            p = views / filename
            key = p.relative_to(args.project).as_posix()
            if key in locks and locks[key] != sha256_file(p):
                raise ValueError("Changed historical view")
        index = resolve_project_target(assets.context, base / "references" / (manifest + ".json"), label="index")
        row = one(r for r in json.loads(index.read_bytes())["examples"] if r["id"] == case)
        folder = base / "references/cases" / case / "reference"
        for name in ("pose.npz", "mesh.npz", "quality.json"):
            if sha256_file(resolve_project_target(assets.context, folder / name, label="reference")) != row["reference_sha256"][name]:
                raise ValueError("Changed historical reference")
        result_file = results / ("development.json" if split in ("standard", "devel") else "held_out.json")
        historical[result_file.name] = sha256_file(result_file)
        for candidate in CANDIDATES:
            key = f"case{number:02}_{candidate}"
            task = dict(task_id=key, case_id=case, style=style, input_identity=inputs, run_id=args.run_id,
                        source=source, candidate_id=candidate, configuration=CONFIG, assets=pins[candidate])
            ledgers.append(task)
            scores = json.loads(result_file.read_bytes())[candidate][split]["cases"]
            previous = one(r for r in scores if (r["id"], r["style"]) == (case, style))
            references[key] = dict(prediction_id=identity(task), path=folder.relative_to(args.project).as_posix(),
                                   index_sha256=sha256_file(index), files=row["reference_sha256"],
                                   height_mm=row["height_mm"], historical=previous)
    return ledgers, references, historical, dict(candidates=pins, versions=version_files)


def main():
    args = arguments("freeze")
    tasks, refs, scores, candidates = prepare(args)
    d = args.directory
    protocol = dict(
        schema="azimuth.r5a/1", status="FROZEN", utc=datetime.now(timezone.utc).isoformat(),
        git=subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip(),
        source=source_identity(), scripts={p.name: sha256_file(p) for p in (ROOT / "experiments").glob("*.py")},
        input_sha256=write_once(d / "inputs.json", dict(tasks=tasks)),
        references_sha256=write_once(d / "references.json", refs), historical=scores,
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
