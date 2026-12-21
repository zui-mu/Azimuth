"""Replay historical scalar decisions in order. No training or inference."""
import argparse
import json
from hashlib import sha256
from pathlib import Path

from azimuth.adapters.assets import resolve_project_context, resolve_project_target
from azimuth.pipeline.candidate_replay import CANDIDATES
from azimuth.pipeline.prediction import checked_json, write_once
from azimuth.pipeline.run_lock import sha256_file

from .foot_diagnostics import diagnose
from .historical_inputs import RESULTS, STUDIES, LOCKS, SPLITS, normalize_lock
from .selection import ARMS, DEVELOPMENT, choose_checkpoint, select_development, recommend

BASE = "outputs/training/"
RESULT_DIR = BASE + "combined_motion_study/results/"
FAST = {
    "fast_source.json": "b156186d578ad49e2f915cac0cfc879fd20c8884ae19a9637b1683726019db68",
    "control/history.json": "199050d1258cc1d5e234fdcb55e798f9e63fe2038ecfeb7b52ec8978cf7f4441",
    "expanded/history.json": "2932cdfcaa26f091d8217b502921f51f8ee92ec9e52e49efc8bf180553673b25",
}


def pinned(context, key, digest):
    path = resolve_project_target(context, key, label="historical record")
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != digest:
        raise ValueError(f"Historical record changed: {key}")
    return json.loads(raw)


def checkpoints(context):
    fast = {k: pinned(context, RESULT_DIR + k, v) for k, v in FAST.items()}
    result = {}
    for arm in ARMS:
        history = fast[arm + "/history.json"]
        if [r["step"] for r in history] != [200, 400, 600]:
            raise ValueError("Incomplete fast history")
        choice = choose_checkpoint(fast["fast_source.json"], history, historical=True)
        _, step, digest = CANDIDATES[arm]
        for name in (f"weights_{choice['step']}.pt", "weights.pt"):
            path = resolve_project_target(context, RESULT_DIR + arm + "/" + name, label="checkpoint")
            if choice["step"] != step or sha256_file(path) != digest:
                raise ValueError("Fast selection disagrees with replayed weights")
        result[arm] = dict(**choice, sha256=digest)
    return result


def table(context, name):
    data = pinned(context, RESULT_DIR + name, RESULTS[name])
    parts = DEVELOPMENT if name == "development.json" else ("blind", "regression")
    if set(data) != {"source", *ARMS} or any(set(s) != set(parts) for s in data.values()):
        raise ValueError("Unexpected historical partitions")
    cases = {arm: {k: v["cases"] for k, v in splits.items()} for arm, splits in data.items()}
    for splits in cases.values():
        for part, rows in splits.items():
            if len(rows) != (72 if part == "blind" else 48):
                raise ValueError("Incomplete historical population")
    return cases


def indices(context):
    """Only scalar example metadata for the already revealed historical tables."""
    result = {}
    for split, (study, name) in STUDIES.items():
        lock = SPLITS[split]
        prefix = BASE + "seated_pose_continuation/results/" if lock == "acceptance" else RESULT_DIR
        keys = pinned(context, prefix + lock + "_sha256.json", LOCKS[lock])
        members = normalize_lock(keys.items(), lock == "acceptance")
        key = BASE + study + "/references/" + name + ".json"
        rows = pinned(context, key, members[key][1])["examples"]
        expected = {"standard": "val", "regression": "acceptance"}.get(split, split)
        result[split] = {r["id"]: r for r in rows if r["split"] == expected}
    return result


def replay(project, output):
    context = resolve_project_context(project)
    out = resolve_project_target(context, output, label="research evidence")
    if not out.is_dir() or not out.is_relative_to(context.project_root / "outputs/local_audit"):
        raise ValueError("Use a dedicated local audit directory")
    picks = checkpoints(context)
    dev = table(context, "development.json")
    selection = dict(**select_development(dev), checkpoints=picks, inputs={**FAST,
                     "development.json": RESULTS["development.json"]})
    seal = write_once(out / "selection.json", selection)
    selected = checked_json(out / "selection.json", seal)["selected"]
    held = table(context, "held_out.json")
    outcome = recommend(selected, held["source"]["blind"], held[selected]["blind"])
    checked_json(out / "selection.json", seal)
    result = write_once(out / "recommendation.json", dict(**outcome, selection_sha256=seal,
                        held_out_sha256=RESULTS["held_out.json"]))
    # Only after both decisions are sealed may we compare previous answers and
    # stratify the already revealed records (including the regression group).
    verified = checked_json(out / "recommendation.json", result)
    if verified["selection_sha256"] != seal:
        raise ValueError("Unbound recommendation")
    diagnostics = diagnose((dev, held), indices(context))
    write_once(out / "foot_states.json", diagnostics)
    return seal, result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    print(*replay(args.project, args.output))
