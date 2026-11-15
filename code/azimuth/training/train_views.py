"""Train the direct RGB pose initializer on a crossed pose-by-camera dataset."""

import argparse
from hashlib import sha256
from collections import defaultdict
from itertools import combinations
import json
from math import comb
from os import fsync
from pathlib import Path
from random import Random
import sys
from time import perf_counter, sleep

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

# Support direct execution from staging while sharing the project's Azimuth modules.
if __name__ == "__main__" and not __package__:
    _location = argparse.ArgumentParser(add_help=False)
    _location.add_argument("--project", type=Path, default=Path(__file__).resolve().parents[3])
    _project = _location.parse_known_args()[0].project
    sys.path.insert(0, str(_project.resolve() / "code"))
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = "azimuth.training"
    import azimuth.training
    azimuth.training.__path__.insert(0, str(Path(__file__).resolve().parent))

from ..body import BodyModel, load_pose, save_pose
from ..case import finite_array, read_json, write_json
from ..collision import assess_mesh
from .pose_data import IMAGE_HEIGHT, IMAGE_WIDTH, PILOT_SPLITS, pilot_partition
from .pose_net import MultiViewPose, pack_pose, unpack_pose
from .pose_train import (
    EVAL_JOINTS, checkpoint_image_size, infer, modify_rgb, read_checkpoint, reconstruct_joints,
)
from .view_manifest import safe_id, validate_pose_catalog


class CrossedViews:
    """Preflight the shared camera table and cache decoded uint8 image tensors."""

    def __init__(self, project, directory, image_size=(IMAGE_WIDTH, IMAGE_HEIGHT)):
        self.directory = directory
        self.image_size = checkpoint_image_size({"image_size": image_size})
        manifest_path = directory / "manifest.json"
        manifest = read_json(manifest_path)
        self.manifest_sha256 = sha256(manifest_path.read_bytes()).hexdigest()
        self.manifest = manifest
        if manifest.get("complete") is not True or manifest.get("preview") is True:
            raise ValueError("The camera capture manifest is incomplete")
        version = manifest.get("format_version", 1)
        if version == 2:
            self.pose_splits, self.pose_paths = validate_pose_catalog(project, manifest)
        elif version == 1:
            partition = pilot_partition(project)
            self.pose_splits = {key: [case.name for case, _ in rows]
                                for key, rows in partition.items()}
            if manifest.get("pose_splits") != self.pose_splits:
                raise ValueError("The capture manifest must match the recorded pose split")
            self.pose_paths = {case.name: pose_path for rows in partition.values()
                               for case, pose_path in rows}
        else:
            raise ValueError(f"Unsupported capture format {version}")
        self.camera_splits = manifest["camera_splits"]
        if set(self.camera_splits) != set(PILOT_SPLITS):
            raise ValueError("Expected train, validation, and test camera splits")
        camera_ids = [name for role in PILOT_SPLITS for name in self.camera_splits[role]]
        if (not all(safe_id(name) for name in camera_ids)
            or len({name.casefold() for name in camera_ids}) != len(camera_ids)
            or any(len(self.camera_splits[role]) < 3 for role in PILOT_SPLITS)
        ):
            raise ValueError("Camera groups must be disjoint and each contain at least three cameras")
        self.records = {}
        self.cameras = {}
        table = read_json(directory / "cameras.json")
        expected_camera_hash = manifest.get("cameras_sha256")
        if version == 2 and expected_camera_hash is None:
            raise ValueError("Missing camera table fingerprint")
        if expected_camera_hash is not None and sha256(json.dumps(table, sort_keys=True).encode()).hexdigest() != expected_camera_hash:
            raise ValueError("Camera table does not match the renderer fingerprint")
        for record in table:
            name = record["id"]
            if not safe_id(name) or name in self.records:
                raise ValueError(f"Invalid or duplicate camera ID {name!r}")
            width, height = record["width"], record["height"]
            if not isinstance(width, int) or not isinstance(height, int) or min(width, height) <= 0:
                raise ValueError(f"Invalid camera dimensions for {name}")
            k = finite_array(record["K"], (3, 3), f"{name}.K")
            r = finite_array(record["R"], (3, 3), f"{name}.R")
            t = finite_array(record["t"], (3,), f"{name}.t")
            distortion = finite_array(record["distortion"], (5,), f"{name}.distortion")
            if np.any(distortion):
                raise ValueError(f"Expected zero lens distortion for {name}")
            if (min(k[0, 0], k[1, 1]) <= 0 or not np.allclose(k[2], (0, 0, 1))
                or not np.allclose(r @ r.T, np.eye(3), atol=1e-5) or not np.isclose(np.linalg.det(r), 1)):
                raise ValueError(f"Invalid calibrated projection for {name}")
            self.records[name] = record
            self.cameras[name] = torch.tensor(
                np.r_[r.flatten(), t, k[0, 0]/width, k[1, 1]/height,
                      k[0, 2]/width, k[1, 2]/height],
                dtype=torch.float32,
            )
        if set(self.cameras) != set(camera_ids):
            raise ValueError("Camera splits do not cover the shared camera table")
        if manifest.get("expected_images", len(camera_ids) * len(self.pose_paths)) != len(camera_ids) * len(self.pose_paths):
            raise ValueError("Capture image count does not match the crossed design")
        self.labels = {}
        for role in ("train", "validation"):
            self.load_targets(role)
        self.buffer = {}
        missing = [self.image_path(pose, camera) for pose in self.pose_paths for camera in camera_ids
                   if not self.image_path(pose, camera).is_file()]
        if missing:
            raise FileNotFoundError(f"Missing {len(missing)} rendered images, starting with {missing[0]}")

    def image_path(self, pose, camera):
        return self.directory / "views" / pose / f"{camera}.png"

    def load_targets(self, role):
        for case_id in self.pose_splits[role]:
            path = self.pose_paths[case_id]
            expected = self.manifest.get("sources", {}).get(case_id, {}).get("_pose")
            if expected is not None and sha256(path.read_bytes()).hexdigest() != expected:
                raise ValueError(f"Pose label changed since rendering {case_id}")
            pose, transl = load_pose(path)
            self.labels[case_id] = (torch.from_numpy(pose), torch.from_numpy(transl))

    def image_tensor(self, pose, camera, image_size=None):
        image_size = self.image_size if image_size is None else tuple(image_size)
        key = (pose, camera, image_size)
        if key not in self.buffer:
            record = self.records[camera]
            with Image.open(self.image_path(pose, camera)) as image:
                if image.format != "PNG" or image.size != (record["width"], record["height"]):
                    raise ValueError(f"Image does not match camera {camera} for {pose}")
                rgb = image.convert("RGB").resize(image_size, Image.Resampling.LANCZOS)
                self.buffer[key] = torch.from_numpy(np.array(rgb, dtype=np.uint8).transpose(2, 0, 1))
        return self.buffer[key]

    def batch(self, samples, device, *, image_source=None, camera_only=False, image_size=None):
        image_size = self.image_size if image_size is None else checkpoint_image_size({"image_size": image_size})
        width, height = image_size
        q, t = zip(*(self.labels[pose] for pose, _ in samples))
        cameras = torch.stack([torch.stack([self.cameras[camera] for camera in triplet])
                               for _, triplet in samples])
        if camera_only:
            images = torch.zeros((len(samples), 3, 3, height, width), device=device)
        else:
            donor = image_source if image_source is not None else [pose for pose, _ in samples]
            images = torch.stack([torch.stack([self.image_tensor(pose, camera, image_size) for camera in triplet])
                                  for pose, (_, triplet) in zip(donor, samples)])
            images = images.to(device, dtype=torch.float32).div_(127.5).sub_(1.)
        return images, cameras.to(device), torch.stack(q).to(device), torch.stack(t).to(device)


def sample_triplets(ids, count, rng):
    maximum = comb(len(ids), 3)
    if maximum <= count:
        return list(combinations(sorted(ids), 3))
    chosen = {}
    while len(chosen) < count:
        chosen[tuple(sorted(rng.sample(ids, 3)))] = None
    return list(chosen)


def chunks(values, size):
    for start in range(0, len(values), size):
        yield values[start:start + size]


def joint_error_mm(body, q, t, true_q, true_t):
    actual = reconstruct_joints(body, true_q, true_t)[:, EVAL_JOINTS]
    prediction = reconstruct_joints(body, q, t)[:, EVAL_JOINTS]
    return 1000 * torch.linalg.vector_norm(prediction - actual, dim=-1)


def validate(network, data, body, samples, batch_size, device, checkpoint, camera_only):
    network.eval()
    count, total = 0, 0.
    with torch.no_grad():
        for sample in chunks(samples, batch_size):
            images, cams, q, t = data.batch(sample, device, camera_only=camera_only)
            pred_q, pred_t = infer(network, images, cams,
                                   checkpoint["target_mean"], checkpoint["target_scale"], checkpoint["fixed_pose"])
            joint_errors = joint_error_mm(body, pred_q, pred_t, q, t)
            total += joint_errors.sum().item()
            count += joint_errors.numel()
    return total / count


def training_options(args):
    return {
        "eval_interval": args.eval_interval or max(1, min(100, args.steps // 20)),
        "lr_patience": args.lr_patience, "lr_factor": args.lr_factor,
        "min_lr": args.min_lr, "improvement_mm": args.improvement_mm,
        "early_stop_patience": args.early_stop_patience,
        "early_stop_min_steps": args.early_stop_min_steps,
    }


def training_selection(path, eligible):
    if path is None:
        return {"training_pose_ids": list(eligible)}
    payload = path.read_bytes()
    selected = json.loads(payload)
    if (not isinstance(selected, list) or not selected
        or any(not isinstance(pose, str) or pose not in eligible for pose in selected)
        or len(set(selected)) != len(selected)):
        raise ValueError("Expected a nonempty JSON list of unique eligible training pose IDs")
    return {
        "training_pose_ids": selected,
        "training_pose_ids_sha256": sha256(payload).hexdigest(),
    }


def normalization(data, training_pose_ids, device):
    poses, translations = zip(*(data.labels[pose] for pose in training_pose_ids))
    poses, translations = torch.stack(poses).to(device), torch.stack(translations).to(device)
    target = pack_pose(poses, translations)
    variation = target.std(dim=0, unbiased=False)
    floors = target.new_tensor([.025] * 66 + [.008] * 3)
    return {
        "target_mean": target.mean(dim=0), "target_scale": variation.maximum(floors),
        "fixed_pose": poses.mean(dim=0),
    }, variation


def atomic_write(path, write):
    temporary = path.with_name(f".{path.name}.tmp")
    try:
        with temporary.open("wb") as stream:
            write(stream)
            stream.flush()
            fsync(stream.fileno())
        # Windows readers can briefly deny replacement while holding the target open.
        for delay in (.02, .04, .08, .16, .32, .64):
            try:
                temporary.replace(path)
                return
            except PermissionError:
                sleep(delay)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def atomic_json(path, value):
    payload = (json.dumps(value, indent=2, allow_nan=False) + "\n").encode("utf-8")
    atomic_write(path, lambda stream: stream.write(payload))


def verify_resume_config(saved, current):
    changed = sorted(key for key in saved.keys() | current.keys() if saved.get(key) != current.get(key))
    if changed:
        raise ValueError(f"Resume configuration changed: {', '.join(changed)}")


def publish_training(output, state, checkpoint, camera_only, progress, *, weights_changed):
    summary = {
        "step": state["best_step"], "validation_joint_mm": state["best_error"],
        "completed_steps": state["step"], "stopping_reason": state["stopping_reason"],
        "learning_rate": state["optimizer_state"]["param_groups"][0]["lr"],
        "seconds": state["seconds"],
    }
    if weights_changed:
        weights = {key: value.cpu() if isinstance(value, torch.Tensor) else value
                   for key, value in checkpoint.items()}
        weights.update(camera_only=camera_only, epoch=state["best_step"], model_state=state["best_model_state"])
        atomic_write(output / "weights.pt", lambda stream: torch.save(weights, stream))
    atomic_json(output / "curve.json", state["history"])
    if progress is not None:
        progress(summary)
    return summary


def train_network(data, body, output, samples, checkpoint, args, camera_only, *, progress=None):
    options = training_options(args)
    config = {
        **options, "steps": args.steps, "seed": args.seed, "device": args.device,
        "threads": args.threads, "batch_size": args.batch_size,
        "dataset_manifest_sha256": checkpoint["dataset_manifest_sha256"],
        "image_size": list(checkpoint_image_size(checkpoint)),
        "camera_only": camera_only, "validation_samples": samples,
    }
    for key in ("training_pose_ids", "training_pose_ids_sha256"):
        if key in checkpoint:
            config[key] = checkpoint[key]
    torch.manual_seed(args.seed)
    rng = Random(args.seed)
    camera_rng = Random(args.seed) if getattr(data, "manifest", {}).get("format_version") == 2 else rng
    image_rng = torch.Generator(device=args.device).manual_seed(args.seed + 1)
    network = MultiViewPose().to(args.device)
    optimizer = torch.optim.AdamW(network.parameters(), lr=.001, weight_decay=.001)
    scheduler = None
    if options["lr_patience"] is not None:
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, factor=options["lr_factor"], patience=options["lr_patience"],
            threshold=options["improvement_mm"], threshold_mode="abs", min_lr=options["min_lr"],
        )
    train_poses = checkpoint.get("training_pose_ids", data.pose_splits["train"])
    train_cameras = data.camera_splits["train"]
    mean, scale, fixed = (checkpoint[key] for key in ("target_mean", "target_scale", "fixed_pose"))
    eval_interval = options["eval_interval"]
    batch_size = min(args.batch_size, len(train_poses))
    state = {
        "format_version": 1, "config": config, "step": 0, "seconds": 0.,
        "best_error": float("inf"), "best_step": None, "best_model_state": None,
        "patience_error": float("inf"), "patience_step": 0,
        "train_loss": 0., "recent_steps": 0, "history": [], "stopping_reason": None,
    }
    state_path = output / "training_state.pt"
    if state_path.exists():
        if not args.resume:
            raise FileExistsError(f"--resume is required for {output}")
        state = torch.load(state_path, map_location="cpu", weights_only=True)
        if state["format_version"] != 1:
            raise ValueError("Unsupported training state format")
        verify_resume_config(state["config"], config)
        summary = publish_training(output, state, checkpoint, camera_only, progress, weights_changed=True)
        if state["stopping_reason"] is not None:
            return summary
        network.load_state_dict(state["model_state"])
        optimizer.load_state_dict(state["optimizer_state"])
        if scheduler is not None:
            scheduler.load_state_dict(state["scheduler_state"])
        rng.setstate(state["sampling_rng"])
        if camera_rng is not rng:
            camera_rng.setstate(state["camera_sampling_rng"])
        image_rng.set_state(state["augmentation_rng"])
        torch.set_rng_state(state["torch_rng"])
        if args.device == "cuda":
            torch.cuda.set_rng_state(state["cuda_rng"])
    elif any((output / name).exists() for name in ("weights.pt", "curve.json")):
        raise FileNotFoundError(f"Missing resumable training state {state_path}")

    elapsed = state["seconds"]
    train_loss, recent_steps = state["train_loss"], state["recent_steps"]
    start = perf_counter()
    # The same random camera triplet is observed for every sampled pose in a batch.
    # A separate camera stream keeps version 2 draws matched across different pose subsets.
    for step in range(state["step"] + 1, args.steps + 1):
        network.train()
        triplet = tuple(camera_rng.sample(train_cameras, 3))
        examples = [(pose, triplet) for pose in rng.sample(train_poses, batch_size)]
        images, cameras, q, t = data.batch(examples, args.device, camera_only=camera_only)
        if not camera_only:
            images = modify_rgb(images, image_rng)
        native = pack_pose(q, t)
        raw = network(images, cameras)
        estimated = raw * scale + mean
        pq, pt = unpack_pose(estimated, fixed)
        target_joints = reconstruct_joints(body, q, t)[:, EVAL_JOINTS]
        joints = reconstruct_joints(body, pq, pt)[:, EVAL_JOINTS]
        loss_parameters = F.smooth_l1_loss(raw, (native - mean) / scale)
        loss_joints = F.smooth_l1_loss(joints / .05, target_joints / .05)
        loss = loss_parameters + loss_joints
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        train_loss += loss.item()
        recent_steps += 1
        if step == 1 or step % eval_interval == 0 or step == args.steps:
            error = validate(network, data, body, samples, args.batch_size, args.device, checkpoint, camera_only)
            if not np.isfinite(error):
                raise RuntimeError("Validation error is not finite")
            weights_changed = error < state["best_error"]
            if weights_changed:
                state.update(best_error=error, best_step=step, best_model_state={
                    key: value.detach().cpu().clone() for key, value in network.state_dict().items()
                })
            if error <= state["patience_error"] - options["improvement_mm"]:
                state.update(patience_error=error, patience_step=step)
            if scheduler is not None:
                scheduler.step(error)
            if step == args.steps:
                state["stopping_reason"] = "max_steps"
            elif (options["early_stop_patience"] is not None
                  and step >= options["early_stop_min_steps"]
                  and step - state["patience_step"] >= options["early_stop_patience"]):
                state["stopping_reason"] = "early_stopping"
            seconds = elapsed + perf_counter() - start
            state["history"].append({
                "step": step, "training_loss": train_loss / recent_steps,
                "validation_joint_mm": error, "seconds": seconds,
                "learning_rate": optimizer.param_groups[0]["lr"],
            })
            train_loss, recent_steps = 0., 0
            state.update(
                step=step, seconds=seconds, train_loss=train_loss, recent_steps=recent_steps,
                model_state=network.state_dict(), optimizer_state=optimizer.state_dict(),
                scheduler_state=scheduler.state_dict() if scheduler is not None else None,
                sampling_rng=rng.getstate(), augmentation_rng=image_rng.get_state(),
                torch_rng=torch.get_rng_state(),
                cuda_rng=torch.cuda.get_rng_state() if args.device == "cuda" else None,
            )
            if camera_rng is not rng:
                state["camera_sampling_rng"] = camera_rng.getstate()
            # The journal is authoritative if a crash interrupts publication of the derived files.
            atomic_write(state_path, lambda stream: torch.save(state, stream))
            summary = publish_training(output, state, checkpoint, camera_only, progress, weights_changed=weights_changed)
            print(output.name, step, f"validation {error:.3f} mm, best {state['best_error']:.3f} mm, "
                  f"lr {summary['learning_rate']:.3g}", flush=True)
            if state["stopping_reason"] is not None:
                return summary


def save_estimate(directory, body, chair, q, t, q_ref, t_ref):
    directory.mkdir(parents=True, exist_ok=True)
    vertices, joints = body(q, t)
    actual_vertices, _ = body(q_ref, t_ref)
    save_pose(directory / "pose.npz", q.numpy(), t.numpy())
    np.savez_compressed(directory / "mesh.npz", vertices=vertices.numpy(), faces=body.faces, joints_m=joints.numpy())
    contact = assess_mesh(vertices.numpy(), body.faces, chair, body.template)
    return {
        "mesh_mpvpe_mm": 1000 * torch.linalg.vector_norm(vertices - actual_vertices, dim=-1).mean().item(),
        "contact": contact,
    }


def evaluation_variant(rows, *, by_pose=False):
    metrics = ("joint_mpjpe_mm", "pelvis_error_mm")

    def average(samples):
        return {key: float(np.mean([row[key] for row in samples])) for key in metrics}

    result = {"sample_count": len(rows), **average(rows), "by_triplet": rows}
    if by_pose:
        grouped = defaultdict(list)
        for row in rows:
            grouped[row["pose_id"]].append(row)
        result["by_pose"] = {pose: average(samples) for pose, samples in grouped.items()}
    return result


def within_origin_donors(poses, manifest):
    by_origin = defaultdict(list)
    for pose in poses:
        by_origin[manifest["pose_files"][pose]["origin"]].append(pose)
    singletons = [origin for origin, group in by_origin.items() if len(group) < 2]
    if singletons:
        return None, f"Need at least two poses per origin. Singleton origins: {', '.join(singletons)}"
    return {pose: group[(index + 1) % len(group)]
            for group in by_origin.values() for index, pose in enumerate(group)}, None


def evaluate(data, body, output, args, test_triplets):
    expanded = data.manifest.get("format_version") == 2
    model_paths = {"rgb": output / "rgb" / "weights.pt", "camera_only": output / "camera_only" / "weights.pt"}
    if not expanded:
        model_paths["old_rgb"] = args.old_weights
    models = {}
    for variant, path in model_paths.items():
        network, config = read_checkpoint(path)
        if config["split"] != data.pose_splits:
            raise ValueError(f"{variant} checkpoint disagrees with the pose split")
        models[variant] = network, config
    chair = read_json(args.project / "model" / "chair.json")
    _, config = models["rgb"]
    if expanded and any(saved["training_pose_ids"] != config["training_pose_ids"] for _, saved in models.values()):
        raise ValueError("Evaluation checkpoints disagree on the actual training poses")
    rgb_size = checkpoint_image_size(config)
    mean, fixed = config["target_mean"], config["fixed_pose"]
    results = {}
    for role, regime in (
        ("test", "unseen_poses_unseen_cameras"),
        ("train", "training_pool_poses_unseen_cameras" if expanded else "training_poses_unseen_cameras"),
    ):
        pose_subset = data.pose_splits[role]
        donor = {pose: pose_subset[(i+1) % len(pose_subset)] for i, pose in enumerate(pose_subset)}
        shuffle_donors = {"rgb_shuffled": donor}
        if expanded:
            same_origin, unavailable_reason = within_origin_donors(pose_subset, data.manifest)
            within_origin = {"policy": "Cycle the evaluation split order independently within each origin"}
            if same_origin is None:
                within_origin.update(status="not_available", reason=unavailable_reason)
            else:
                shuffle_donors["rgb_shuffled_within_origin"] = same_origin
                within_origin.update(status="available", donors=same_origin)
        samples = [(pose, triplet) for pose in pose_subset for triplet in test_triplets]
        scores = defaultdict(list)
        by_case = {}
        with torch.inference_mode():
            for batch in chunks(samples, args.batch_size):
                images, cams, q, t = data.batch(batch, "cpu", image_size=rgb_size)
                image_batches = {(rgb_size, False): images}
                predictions = {"training_mean": unpack_pose(mean.expand(len(batch), -1), fixed)}
                for variant, (network, saved) in models.items():
                    key = (checkpoint_image_size(saved), saved["camera_only"])
                    if key not in image_batches:
                        image_batches[key], _, _, _ = data.batch(
                            batch, "cpu", image_size=key[0], camera_only=key[1],
                        )
                    x = image_batches[key]
                    predictions[variant] = infer(network, x, cams, saved["target_mean"],
                                                 saved["target_scale"], saved["fixed_pose"])
                new_network, _ = models["rgb"]
                for variant, donors in shuffle_donors.items():
                    shuffled, _, _, _ = data.batch(
                        batch, "cpu", image_size=rgb_size, image_source=[donors[pose] for pose, _ in batch],
                    )
                    predictions[variant] = infer(new_network, shuffled, cams, mean, config["target_scale"], fixed)
                for variant, (pose, transl) in predictions.items():
                    errors = joint_error_mm(body, pose, transl, q, t)
                    for i, (case, triplet) in enumerate(batch):
                        row = {"pose_id": case, "camera_ids": list(triplet),
                               "joint_mpjpe_mm": errors[i, 1:].mean().item(),
                               "pelvis_error_mm": errors[i, 0].item()}
                        if role == "test" and triplet == test_triplets[0]:
                            directory = output / "predictions" / case / variant
                            row.update(save_estimate(directory, body, chair, pose[i], transl[i], q[i], t[i]))
                            write_json(directory / "metrics.json", row)
                            by_case.setdefault(case, {})[variant] = row
                        scores[variant].append(row)
        results[regime] = {
            "pose_count": len(pose_subset), "triplets_per_pose": len(test_triplets),
            "rgb_shuffle_donors": donor,
            "variants": {variant: evaluation_variant(rows, by_pose=expanded) for variant, rows in scores.items()},
            "example_meshes": by_case,
        }
        print(regime, {v: round(m["joint_mpjpe_mm"], 3) for v, m in results[regime]["variants"].items()}, flush=True)
        if expanded:
            results[regime]["rgb_shuffled_within_origin"] = within_origin
            for origin in ("pilot", "expanded"):
                poses = [pose for pose in pose_subset if data.manifest["pose_files"][pose]["origin"] == origin]
                if not poses:
                    continue
                name = f"{origin}_{regime}"
                results[name] = {
                    "pose_count": len(poses), "triplets_per_pose": len(test_triplets),
                    "rgb_shuffle_donors": {pose: donor[pose] for pose in poses},
                    "variants": {variant: evaluation_variant([row for row in rows if row["pose_id"] in poses],
                                                             by_pose=True)
                                 for variant, rows in scores.items()},
                    "example_meshes": {pose: by_case[pose] for pose in poses if pose in by_case},
                    "rgb_shuffled_within_origin": dict(within_origin),
                }
                if same_origin is not None:
                    results[name]["rgb_shuffled_within_origin"]["donors"] = {pose: same_origin[pose] for pose in poses}
                print(name, {v: round(m["joint_mpjpe_mm"], 3) for v, m in results[name]["variants"].items()},
                      flush=True)
    atomic_json(output / "evaluation.json", results)
    return results


def run(args):
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    report_path = output / "training.json"
    if any(output.iterdir()) and not args.resume:
        raise FileExistsError(f"Use --resume for an existing output directory: {output}")
    if args.resume and not report_path.exists() and any(
        entry.name != ".training.json.tmp" for entry in output.iterdir()
    ):
        raise FileNotFoundError(f"Missing resumable experiment configuration {report_path}")
    image_size = (args.image_width, args.image_height)
    data = CrossedViews(args.project, args.dataset, image_size=image_size)
    expanded = data.manifest.get("format_version") == 2
    if not expanded:
        if args.old_weights is None:
            args.old_weights = args.project / "outputs" / "training" / "rgb_pose_pilot" / "rgb" / "weights.pt"
        args.old_weights = args.old_weights.resolve()
    selection_path = getattr(args, "training_pose_ids", None)
    selection = training_selection(selection_path, data.pose_splits["train"])
    active_poses = selection["training_pose_ids"]
    subset_config = selection if expanded or selection_path is not None else {}
    body = BodyModel(args.project / "model" / "smplx" / "SMPLX_NEUTRAL.npz").to(args.device)
    statistics, variation = normalization(data, active_poses, args.device)
    evaluation_seed = args.seed if args.evaluation_seed is None else args.evaluation_seed
    validation_triplets = sample_triplets(data.camera_splits["validation"], args.triplets, Random(evaluation_seed + 3))
    test_triplets = sample_triplets(data.camera_splits["test"], args.triplets, Random(evaluation_seed + 4))
    validation_samples = [(pose, triplet) for pose in data.pose_splits["validation"]
                          for triplet in validation_triplets]
    checkpoint = {"format_version": 1, **statistics, **subset_config, "split": data.pose_splits,
                  "camera_splits": data.camera_splits, "dataset_manifest_sha256": data.manifest_sha256,
                  "image_size": list(image_size)}
    config = {"steps": args.steps, "seed": args.seed, "evaluation_seed": evaluation_seed,
              "device": args.device, "threads": args.threads, "torch_version": str(torch.__version__),
              "project": str(args.project), "dataset": str(args.dataset), **subset_config,
              "batch_size": min(args.batch_size, len(active_poses)), "requested_batch_size": args.batch_size,
              "image_size": list(image_size), "training_options": training_options(args),
              "splits": data.pose_splits, "camera_splits": data.camera_splits,
              "validation_triplets": [list(triplet) for triplet in validation_triplets],
              "test_triplets": [list(triplet) for triplet in test_triplets],
              "requested_triplets": args.triplets,
              "dataset_manifest_sha256": data.manifest_sha256,
              "capture": {key: data.manifest[key] for key in ("render", "engine", "samples", "seed")
                          if key in data.manifest},
              "trained_output_coordinates": variation.numel(),
              "nonconstant_label_coordinates": int(torch.count_nonzero(variation > 1e-6)),
              "input_image_count": len(active_poses) * len(data.camera_splits["train"])}
    if expanded or selection_path is not None:
        config["training_pool_image_count"] = len(data.pose_splits["train"]) * len(data.camera_splits["train"])
    if not expanded:
        config.update(old_weights=str(args.old_weights),
                      old_weights_sha256=sha256(args.old_weights.read_bytes()).hexdigest())
    report = {**config, "training": {}}
    if report_path.exists():
        saved = read_json(report_path)
        report["training"] = saved.pop("training")
        verify_resume_config(saved, config)
    else:
        atomic_json(report_path, report)
    for name in ("rgb", "camera_only"):
        dest = output / name
        dest.mkdir(exist_ok=args.resume)

        def progress(summary):
            report["training"][name] = summary
            atomic_json(report_path, report)

        train_network(data, body, dest, validation_samples, checkpoint,
                      args, camera_only=(name == "camera_only"), progress=progress)
    if not args.train_only:
        data.load_targets("test")
        evaluate(data, body.cpu(), output, args, test_triplets)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for path in ("project", "dataset", "output"):
        parser.add_argument(f"--{path}", type=Path, required=True)
    parser.add_argument("--old-weights", type=Path)
    parser.add_argument("--training-pose-ids", type=Path, help="JSON list restricting the eligible training pose pool")
    parser.add_argument("--steps", type=int, default=2400)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--triplets", type=int, default=32)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--evaluation-seed", type=int, help="Seed for frozen evaluation triplets (defaults to --seed)")
    parser.add_argument("--image-width", type=int, default=IMAGE_WIDTH)
    parser.add_argument("--image-height", type=int, default=IMAGE_HEIGHT)
    parser.add_argument("--eval-interval", type=int, help="Optimizer steps between validation checks")
    parser.add_argument("--lr-patience", type=int, help="Enable plateau scheduling with this validation-check patience")
    parser.add_argument("--lr-factor", type=float, default=.5)
    parser.add_argument("--min-lr", type=float, default=1e-5)
    parser.add_argument("--improvement-mm", type=float, default=.02)
    parser.add_argument("--early-stop-patience", type=int, help="Optimizer steps without a significant improvement")
    parser.add_argument("--early-stop-min-steps", type=int, default=0)
    parser.add_argument("--resume", action="store_true", help="Resume at the latest saved validation boundary")
    parser.add_argument("--train-only", action="store_true", help="Skip evaluation on the test split")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    if min(args.steps, args.batch_size, args.triplets, args.threads) < 1:
        parser.error("Steps, batch size, triplets, and threads must be positive")
    if min(args.image_width, args.image_height) < 1:
        parser.error("Image width and height must be positive")
    if args.eval_interval is not None and args.eval_interval < 1:
        parser.error("Evaluation interval must be positive")
    if args.lr_patience is not None and args.lr_patience < 0:
        parser.error("LR patience must be nonnegative")
    if not 0 < args.lr_factor < 1 or not 0 <= args.min_lr <= .001:
        parser.error("LR factor must be between 0 and 1 and minimum LR between 0 and .001")
    if not np.isfinite(args.improvement_mm) or args.improvement_mm < 0:
        parser.error("Minimum improvement must be nonnegative and finite")
    if args.early_stop_patience is not None and args.early_stop_patience < 1:
        parser.error("Early-stop patience must be positive")
    if args.early_stop_min_steps < 0:
        parser.error("Earliest stopping step must be nonnegative")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable for the current PyTorch")
    torch.set_num_threads(args.threads)
    for attr in ("project", "dataset", "output"):
        setattr(args, attr, getattr(args, attr).resolve())
    if read_json(args.dataset / "manifest.json").get("format_version", 1) == 1:
        if args.old_weights is None:
            args.old_weights = args.project / "outputs" / "training" / "rgb_pose_pilot" / "rgb" / "weights.pt"
        args.old_weights = args.old_weights.resolve()
        read_checkpoint(args.old_weights)
    run(args)


if __name__ == "__main__":
    main()




