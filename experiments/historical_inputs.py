"""Provenance for the bounded, previously viewed historical regression corpus."""
import json
from pathlib import PurePosixPath

from azimuth.adapters.assets import resolve_project_context, resolve_project_target
from azimuth.pipeline.prediction import identity
from azimuth.pipeline.run_lock import sha256_file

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



# Original study manifests and R4-F result evidence. Never regenerate from a replay.
LOCKS = {
    "blind": "8505d90f3ab4b530ffb906b23387844419210454b28387e45841328da1808a0b",
    "development": "3ef45cbbd2f82c1c824b1ffe7b2263d340e94b513423f0d9f13d0521c9eec4b5",
    "acceptance": "5202352523286c1311fac4d2b94068caa9d0ce4d8559c193df97a774c5f3bea4",
}
RESULTS = {
    "development.json": "c9463f78a1bd481061be23329d3e20671f4641fcb35cd7264b941936f6c37273",
    "held_out.json": "39e02962620ebe27e157e6e2681f5cb65cccf2569e1064cd9e6459c0e7b03809",
}
SPLITS = {"blind": "blind", "devel": "development", "standard": "development", "regression": "acceptance"}


def normalize_lock(pairs, acceptance):
    out = {}
    for original, digest in pairs:
        key = original.replace("\\", "/") if acceptance else original
        if ("\\" in key or ":" in key or any(x in ("", ".", "..") for x in key.split("/"))):
            raise ValueError("Invalid historical key")
        if acceptance:
            key = "outputs/training/seated_pose_continuation/" + key
        if key in out:
            raise ValueError("Duplicate historical identity")
        out[key] = original, digest
    return out


def checked_member(entries, key, actual):
    if key not in entries or entries[key][1] != actual:
        raise ValueError(f"Missing or changed historical member {key}")
    return entries[key]


def history(project, work):
    """Rebuild trusted references for either a new freeze or an existing prediction ledger."""
    ctx = resolve_project_context(project)

    def path(key):
        return resolve_project_target(ctx, key, label="historical evidence")

    def pinned(key, digest):
        p = path(key)
        if sha256_file(p) != digest:
            raise ValueError(f"Historical version mismatch: {key}")
        return p.read_bytes()

    results_dir = "outputs/training/combined_motion_study/results/"
    results = {n: json.loads(pinned(results_dir + n, h)) for n, h in RESULTS.items()}
    locks, evidence, refs = {}, [], {}
    for name, digest in LOCKS.items():
        base = "outputs/training/seated_pose_continuation/results/" if name == "acceptance" else results_dir
        filename = base + name + "_sha256.json"
        pairs = json.loads(pinned(filename, digest), object_pairs_hook=list)
        locks[name] = filename, digest, normalize_lock(pairs, name == "acceptance")
    tasks = {t["task_id"]: t for t in work}
    if len(tasks) != len(work):
        raise ValueError("Duplicate tasks")
    for number, (split, case, style) in enumerate(CASES, 1):
        study, manifest = STUDIES[split]
        base = f"outputs/training/{study}/"
        lock, digest, entries = locks[SPLITS[split]]

        def check(key, kind, via_index=None):
            actual = sha256_file(path(key))
            if via_index is None:
                original, expected = checked_member(entries, key, actual)
            else:
                original, expected = via_index
                if actual != expected:
                    raise ValueError("Changed indexed reference")
            evidence.append(dict(case=case, style=style, kind=kind, source_study=study,
                                 lock_file=lock, lock_file_sha256=digest, original_key=original,
                                 normalized_identity=key, expected_sha256=expected, actual_sha256=actual,
                                 verification_status="verified"))
            return actual

        views = base + f"captures/{style}/cases/{case}/views"
        inputs = tasks[f"case{number:02}_source"]["input_identity"]
        images = {v["relative_path"]: v["file_sha256"] for v in inputs["views"]}
        if (inputs["case_directory"] != views or len(images) != 3 or len(inputs["views"]) != 3
                or check(views + "/cameras.json", "camera") != inputs["cameras_json_sha256"]):
            raise ValueError("Invalid historical view group")
        for image, expected in images.items():
            if (PurePosixPath(image).parts[:1] != ("images",) or len(PurePosixPath(image).parts) != 2
                    or check(views + "/" + image, "rgb") != expected):
                raise ValueError("Invalid historical RGB")
        index = base + f"references/{manifest}.json"
        index_hash = check(index, "index")
        row = one(r for r in json.loads(path(index).read_bytes())["examples"] if r["id"] == case)
        folder = base + f"references/cases/{case}/reference"
        for name in ("pose.npz", "mesh.npz", "quality.json"):
            expected = row["reference_sha256"][name]
            # The standard lock pins quality via the signed-off examples_dev index only.
            via = (entries[index][0], expected) if (split, name) == ("standard", "quality.json") else None
            if check(folder + "/" + name, "via_index" if via else "reference", via) != expected:
                raise ValueError("Index and file disagree")
        result = "development.json" if split in ("standard", "devel") else "held_out.json"
        for candidate in ("source", "control", "expanded"):
            key = f"case{number:02}_{candidate}"
            task = tasks[key]
            if ((task["candidate_id"], task["case_id"], task["style"]) != (candidate, case, style)
                    or task["input_identity"] != inputs):
                raise ValueError("Historical task mismatch")
            previous = one(r for r in results[result][candidate][split]["cases"]
                           if (r["id"], r["style"]) == (case, style))
            refs[key] = dict(prediction_id=identity(task), path=folder, index_sha256=index_hash,
                             files=row["reference_sha256"], height_mm=row["height_mm"], historical=previous)
    if tasks.keys() != refs.keys():
        raise ValueError("Unexpected historical tasks")
    return refs, evidence
