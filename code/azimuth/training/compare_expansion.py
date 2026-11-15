"""Audit and compare the two completed Azimuth pose-expansion runs."""

import argparse
from hashlib import file_digest, sha256
import json
from math import isclose, isfinite
from pathlib import Path
from random import Random
from statistics import fmean


METRICS = ("joint_mpjpe_mm", "pelvis_error_mm")
MODELS = ("rgb", "camera_only")
VARIANTS = (*MODELS, "training_mean", "rgb_shuffled", "rgb_shuffled_within_origin")
CONTROLS = ("training_mean", "camera_only", "rgb_shuffled", "rgb_shuffled_within_origin")
ORIGINS = ("pilot", "expanded")
REGIMES = {"test": "unseen_poses_unseen_cameras", "train": "training_pool_poses_unseen_cameras"}
SIZES = {"train": (8, 16, 1080), "validation": (2, 4, 36), "test": (2, 4, 36)}
OPTIONS = dict(eval_interval=100, lr_patience=10, lr_factor=.5, min_lr=1e-5, improvement_mm=.02,
               early_stop_patience=4000, early_stop_min_steps=12000)
COMMON = dict(steps=30000, seed=2026, evaluation_seed=2026, device="cpu", threads=4,
              batch_size=8, requested_batch_size=8, image_size=[192, 144], training_options=OPTIONS,
              requested_triplets=32, trained_output_coordinates=69, training_pool_image_count=25920)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def nonnegative(value):
    return type(value) in (int, float) and isfinite(value) and value >= 0


def frozen_triplets(camera_ids, seed):
    rng = Random(seed)
    selected = {}
    while len(selected) < COMMON["requested_triplets"]:
        selected[tuple(sorted(rng.sample(camera_ids, 3)))] = None
    return [list(triplet) for triplet in selected]


def validate_dataset(dataset):
    payload = (dataset / "manifest.json").read_bytes()
    manifest = json.loads(payload)
    require(manifest["format_version"] == 2 and manifest["complete"] is True and manifest["preview"] is False,
            "Expected a completed format 2 dataset")
    splits, camera_splits, pose_files = (manifest[key] for key in ("pose_splits", "camera_splits", "pose_files"))
    require(set(splits) == set(camera_splits) == set(SIZES), "Dataset split names differ from the study protocol")
    all_poses = [pose for split in splits.values() for pose in split]
    all_cameras = [camera for split in camera_splits.values() for camera in split]
    require(len(all_poses) == len(set(all_poses)) and set(all_poses) == set(pose_files),
            "Pose catalog and splits disagree")
    require(len(all_cameras) == len(set(all_cameras)), "Camera IDs repeat within or across dataset splits")
    group_ids = {pose_files[pose]["group_id"] for pose in all_poses}
    require(len(group_ids) == len(all_poses), "The study requires one pose per independent base-pose group")
    by_origin = {}
    for role, (pilot, expanded, cameras) in SIZES.items():
        by_origin[role] = {origin: [pose for pose in splits[role] if pose_files[pose]["origin"] == origin]
                           for origin in ORIGINS}
        require(len(splits[role]) == pilot + expanded and len(camera_splits[role]) == cameras
                and [len(by_origin[role][origin]) for origin in ORIGINS] == [pilot, expanded],
                f"Invalid {role} pose or camera count")
    cameras = read_json(dataset / "cameras.json")
    camera_hash = sha256(json.dumps(cameras, sort_keys=True).encode()).hexdigest()
    require(camera_hash == manifest["cameras_sha256"], "Dataset camera table fingerprint mismatch")
    require(len(cameras) == len(all_cameras) and {row["id"] for row in cameras} == set(all_cameras),
            "Camera table IDs disagree with the camera splits")
    shared = {**COMMON, "dataset_manifest_sha256": sha256(payload).hexdigest(), "splits": splits,
              "camera_splits": camera_splits, "capture": {key: manifest[key] for key in
              ("render", "engine", "samples", "seed") if key in manifest}}
    for role, offset in (("validation", 3), ("test", 4)):
        shared[f"{role}_triplets"] = frozen_triplets(camera_splits[role], COMMON["evaluation_seed"] + offset)
    return shared, by_origin, camera_hash


def audit_completion(directory, report):
    require(set(report["training"]) == set(MODELS), f"{directory}: expected both trained models")
    results = {}
    for model in MODELS:
        label = f"{directory.name}/{model}"
        summary = report["training"][model]
        completed = summary["completed_steps"]
        require(type(completed) is int and 1 <= completed <= COMMON["steps"], f"{label}: invalid completed steps")
        curve = read_json(directory / model / "curve.json")
        expected_steps = [1, *range(OPTIONS["eval_interval"], completed + 1, OPTIONS["eval_interval"])]
        require([row["step"] for row in curve] == expected_steps, f"{label}: incomplete validation curve")
        patience_error = float("inf")
        for row in curve:
            step = row["step"]
            require(all(nonnegative(row[key]) for key in ("validation_joint_mm", "training_loss", "learning_rate", "seconds")),
                    f"{label}: invalid curve value at step {step}")
            error = row["validation_joint_mm"]
            if error <= patience_error - OPTIONS["improvement_mm"]:
                patience_error, patience_step = error, step
            stopping_reason = None
            if step == COMMON["steps"]:
                stopping_reason = "max_steps"
            elif step >= OPTIONS["early_stop_min_steps"] and step - patience_step >= OPTIONS["early_stop_patience"]:
                stopping_reason = "early_stopping"
            if stopping_reason is not None:
                require(step == completed and summary["stopping_reason"] == stopping_reason,
                        f"{label}: stopping reason or step disagrees with validation history")
                break
        require(stopping_reason is not None and curve[-1]["step"] == completed,
                f"{label}: training has not reached a terminal step")
        best = min(curve, key=lambda row: row["validation_joint_mm"])
        require(all(summary[key] == best[key] for key in ("step", "validation_joint_mm"))
                and all(summary[key] == curve[-1][key] for key in ("learning_rate", "seconds")),
                f"{label}: training summary disagrees with validation history")
        weights = directory / model / "weights.pt"
        require(weights.stat().st_size > 0, f"{label}: empty weight file")
        results[model] = {**summary, "weights": str(weights), "weights_sha256": digest(weights)}
    return results


def audit_training(directory, dataset, shared, expected_poses):
    report = read_json(directory / "training.json")
    for key, value in shared.items():
        require(report.get(key) == value, f"{directory.name}: unexpected {key}")
    require(Path(report["dataset"]).resolve() == dataset, f"{directory.name}: dataset path mismatch")
    active = report["training_pose_ids"]
    require(len(active) == len(expected_poses) and set(active) == set(expected_poses),
            f"{directory.name}: active training pose IDs disagree with protocol")
    require(report["input_image_count"] == len(active) * len(shared["camera_splits"]["train"]),
            f"{directory.name}: active training image count mismatch")
    varying = report["nonconstant_label_coordinates"]
    require(type(varying) is int and 0 <= varying <= COMMON["trained_output_coordinates"],
            f"{directory.name}: invalid number of nonconstant target coordinates")
    return {"directory": str(directory), "training_pose_ids": active, "input_image_count": report["input_image_count"],
            "nonconstant_label_coordinates": varying, "training": audit_completion(directory, report),
            "torch_version": report["torch_version"], "project": report["project"]}


def mean_metrics(rows):
    return {key: fmean(row[key] for row in rows) for key in METRICS}


def check_metrics(stored, actual, label):
    require(all(nonnegative(stored.get(key)) and isclose(stored[key], value, rel_tol=1e-12, abs_tol=1e-12)
                for key, value in actual.items()), f"{label}: stored means disagree with triplet rows")


def cycle(poses):
    return dict(zip(poses, poses[1:] + poses[:1]))


def audit_group(directory, name, group, poses, triplets, donor, within, *, is_test, source=None):
    label = f"{directory.name}/{name}"
    require(group["pose_count"] == len(poses) and group["triplets_per_pose"] == len(triplets),
            f"{label}: pose or triplet count mismatch")
    require(group["rgb_shuffle_donors"] == {pose: donor[pose] for pose in poses},
            f"{label}: whole-split shuffled donors disagree with evaluation order")
    shuffle = group["rgb_shuffled_within_origin"]
    require(shuffle["status"] == "available" and shuffle["donors"] == {pose: within[pose] for pose in poses},
            f"{label}: within-origin shuffled donors disagree with evaluation order")
    require(set(group["variants"]) == set(VARIANTS), f"{label}: expected all five evaluation variants")
    summaries = {"aggregate": {}, "by_pose": {pose: {} for pose in poses}}
    expected = [(pose, triplet) for pose in poses for triplet in triplets]
    pose_set = set(poses)
    examples = {}
    for variant, evaluated in group["variants"].items():
        scope = f"{label}/{variant}"
        rows = evaluated["by_triplet"]
        require(evaluated["sample_count"] == len(expected)
                and [(row["pose_id"], row["camera_ids"]) for row in rows] == expected,
                f"{scope}: rows disagree with frozen pose and camera sample sequence")
        if source is not None:
            parent_rows = source["variants"][variant]["by_triplet"]
            require(rows == [row for row in parent_rows if row["pose_id"] in pose_set],
                    f"{scope}: origin rows differ from their parent evaluation")
        require(all(nonnegative(row.get(key)) for row in rows for key in METRICS),
                f"{scope}: invalid per-triplet metric")
        require(set(evaluated["by_pose"]) == pose_set, f"{scope}: per-pose summary membership mismatch")
        aggregate = mean_metrics(rows)
        check_metrics(evaluated, aggregate, scope)
        summaries["aggregate"][variant] = aggregate
        for index, pose in enumerate(poses):
            offset = index * len(triplets)
            average = mean_metrics(rows[offset:offset + len(triplets)])
            check_metrics(evaluated["by_pose"][pose], average, f"{scope}/{pose}")
            summaries["by_pose"][pose][variant] = average
            if is_test:
                example = rows[offset]
                require(nonnegative(example.get("mesh_mpvpe_mm")) and isinstance(example.get("contact"), dict),
                        f"{scope}/{pose}: missing example mesh metrics")
                if source is None:
                    example_path = directory / "predictions" / pose / variant / "metrics.json"
                    require(read_json(example_path) == example, f"{scope}/{pose}: example metrics disagree with row")
                examples.setdefault(pose, {})[variant] = example
    require(group["example_meshes"] == examples, f"{label}: example mesh summary mismatch")
    return summaries


def audit_evaluation(directory, shared, by_origin):
    raw = read_json(directory / "evaluation.json")
    expected_names = {prefix + regime for regime in REGIMES.values() for prefix in
                      ("", *(f"{origin}_" for origin in ORIGINS))}
    require(set(raw) == expected_names, f"{directory.name}: evaluation groups differ from the format 2 protocol")
    results = {}
    for role, name in REGIMES.items():
        poses = shared["splits"][role]
        donor = cycle(poses)
        within = {pose: donor for ids in by_origin[role].values() for pose, donor in cycle(ids).items()}
        triplets = shared["test_triplets"]
        group = raw[name]
        results[name] = audit_group(directory, name, group, poses, triplets, donor, within, is_test=(role == "test"))
        for origin, ids in by_origin[role].items():
            child_name = f"{origin}_{name}"
            results[child_name] = audit_group(directory, child_name, raw[child_name], ids, triplets, donor, within,
                                              is_test=(role == "test"), source=group)
    return results


def subtract(first, second):
    return {key: first[key] - second[key] for key in METRICS}


def paired_metrics(baseline, expanded):
    return {"baseline": baseline, "expanded": expanded,
            "expanded_minus_baseline": {variant: subtract(expanded[variant], baseline[variant]) for variant in VARIANTS},
            "correct_rgb_gain_vs_control": {run: {control: subtract(metrics[control], metrics["rgb"])
                                                  for control in CONTROLS}
                                            for run, metrics in (("baseline", baseline), ("expanded", expanded))}}


def compare(baseline, expanded, dataset):
    baseline, expanded, dataset = (path.resolve() for path in (baseline, expanded, dataset))
    require(baseline != expanded, "Expected distinct baseline and expanded run directories")
    shared, origins, camera_hash = validate_dataset(dataset)
    runs = {"baseline": audit_training(baseline, dataset, shared, origins["train"]["pilot"]),
            "expanded": audit_training(expanded, dataset, shared, shared["splits"]["train"])}
    for field in ("project", "torch_version"):
        require(runs["baseline"][field] == runs["expanded"][field], f"Runs disagree on {field}")
    validation = {name: run["training"]["rgb"]["validation_joint_mm"] for name, run in runs.items()}
    # Baseline has priority on an exact validation tie, without consulting test scores.
    selected = min(validation, key=validation.get)
    base_results = audit_evaluation(baseline, shared, origins)
    expanded_results = audit_evaluation(expanded, shared, origins)
    groups = {}
    triplets = len(shared["test_triplets"])
    for name, base in base_results.items():
        new = expanded_results[name]
        by_pose = {pose: {"triplet_count": triplets,
                         "baseline_used_for_training": pose in runs["baseline"]["training_pose_ids"],
                         "expanded_used_for_training": pose in runs["expanded"]["training_pose_ids"],
                         **paired_metrics(scores, new["by_pose"][pose])} for pose, scores in base["by_pose"].items()}
        groups[name] = {"pose_count": len(by_pose), "triplets_per_pose": triplets,
                        "pose_triplet_count": len(by_pose) * triplets,
                        **paired_metrics(base["aggregate"], new["aggregate"]), "by_pose": by_pose}
    return {"format_version": 1, "dataset": str(dataset), "cameras_sha256": camera_hash,
            "matched_protocol": shared, "runs": runs,
            "validation_selection": {"run": selected, "intended_use": "comparison report only",
                                     "criterion": "Lowest saved RGB validation error across 13 joints. Baseline wins ties.",
                                     "validation_joint_mm": validation,
                                     "weights": runs[selected]["training"]["rgb"]["weights"]},
            "groups": groups,
            "interpretation": [
                "Each pose contributes 32 camera triplets. Pose triplets are repeated observations of the same pose.",
                "Test MPJPE averages 12 limb joints. Pelvis error is separate. Validation averages all 13 joints.",
                "Control error minus correct RGB error measures the gain from correctly paired RGB. Positive is better.",
                "Expanded error minus baseline error compares models. Negative favors expanded training.",
                "Both runs use a shared 69-output training implementation and adaptive policy. Realized step counts may differ.",
                "Both runs use the same synthetic body and chair. The test covers two pilot and four expanded poses.",
                "The pose expansion mainly varies arms and retains a fixed hand prior. Training has no mesh-contact loss.",
            ]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("baseline", "expanded", "dataset", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    try:
        report = compare(args.baseline, args.expanded, args.dataset)
        payload = json.dumps(report, indent=2, allow_nan=False) + "\n"
        with args.output.open("x", encoding="utf-8") as stream:
            stream.write(payload)
    except (KeyError, OSError, TypeError, ValueError) as error:
        parser.exit(1, f"Comparison failed: {error}\n")
    print(args.output.resolve())


if __name__ == "__main__":
    main()
