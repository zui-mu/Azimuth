"""Replay historical scalar decisions in order. No training or inference."""
import argparse
import json
from hashlib import sha256
from pathlib import Path

from azimuth.adapters.assets import resolve_project_context, resolve_project_target
from azimuth.pipeline.candidate_replay import CANDIDATES
from azimuth.pipeline.prediction import checked_json, write_once
from azimuth.pipeline.run_lock import sha256_file

from scripts.replay_safety import validate_new_output_root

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


# Previously inventoried R4-F versions. The selected pair must additionally
# agree with the candidate registry and the corresponding weights.pt.
INTERMEDIATE = {
    "control": {200: "b3b2bbe213e2cdcc10f8fb6c76f3938fe163eaa30fab115c99c3b1a7ac3e899c",
                400: "ec2c0e22ea3d73af8247c9e5d3d03f4df391745fd97e72c5635143ae3edbe2b9"},
    "expanded": {200: "345f9223cad38ffb2fa5b642a0c96f300ae945f5ac59b0a45fdb2296afa9abb9",
                 400: "52fb28d19ccea8c92cb7556d7f507a9c630853ef4d90a561c783a13e50b739ee"},
}


def checkpoints(context):
    fast = {k: pinned(context, RESULT_DIR + k, v) for k, v in FAST.items()}
    result = {}
    for arm in ARMS:
        history = fast[arm + "/history.json"]
        if [r["step"] for r in history] != [200, 400, 600]:
            raise ValueError("Incomplete fast history")
        choice = choose_checkpoint(fast["fast_source.json"], history, historical=True)
        _, step, digest = CANDIDATES[arm]
        snapshots = {f"weights_{i}.pt": value for i, value in INTERMEDIATE[arm].items()}
        snapshots.update({f"weights_{step}.pt": digest, "weights.pt": digest})
        for name, expected in snapshots.items():
            path = resolve_project_target(context, RESULT_DIR + arm + "/" + name, label="checkpoint")
            if choice["step"] != step or sha256_file(path) != expected:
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


def new_run(context, output):
    root = context.project_root
    out = resolve_project_target(context, output, label="selection run", must_not_exist=True)
    if out.parent.parent != root / "outputs/local_audit":
        raise ValueError("Expected a direct child of an active audit")
    out = validate_new_output_root(out, root)
    protocol = resolve_project_target(context, out.parent / "protocol_selection.json",
                                      label="selection protocol")
    if (not protocol.is_file() or json.loads(protocol.read_bytes()) !=
            {"schema": "azimuth.selection.v1", "audit_id": out.parent.name}):
        raise ValueError("Expected an audit dedicated to selection replay")
    out.mkdir(exist_ok=False)
    return out


def replay(project, output):
    context = resolve_project_context(project)
    out = new_run(context, output)
    picks = checkpoints(context)
    dev = table(context, "development.json")
    selection = dict(**select_development(dev), checkpoints=picks, inputs={**FAST,
                     "development.json": RESULTS["development.json"]})
    seal = write_once(out / "selection.json", selection)
    selected = checked_json(out / "selection.json", seal)["selected"]
    held = table(context, "held_out.json")
    outcome = recommend(selected, held["source"]["blind"], held[selected]["blind"])
    diagnostics = diagnose((dev, held), indices(context))
    feet = write_once(out / "foot_states.json", diagnostics)
    checked_json(out / "selection.json", seal)
    checked_json(out / "foot_states.json", feet)
    result = write_once(out / "recommendation.json", dict(**outcome, selection_sha256=seal,
                        held_out_sha256=RESULTS["held_out.json"]))
    checked_json(out / "recommendation.json", result)
    write_once(out / "complete.json", dict(selection_sha256=seal, recommendation_sha256=result,
                                          foot_states_sha256=feet))
    return seal, result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    print(*replay(args.project, args.output))
