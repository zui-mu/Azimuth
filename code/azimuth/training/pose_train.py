"""Train and apply a direct three-view RGB SMPL-X pose initializer."""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from ..body import BodyModel, JOINT_INDEX, save_pose
from ..case import write_json
from ..detect import JOINT_NAMES
from .pose_data import DEFAULT_IMAGE_SIZE, checkpoint_image_size, load_example, pilot_partition
from .pose_net import MultiViewPose, fk_joints, pack_pose, unpack_pose


EVAL_JOINTS = [JOINT_INDEX[name] for name in ("pelvis", *JOINT_NAMES)]


def prepare_batches(partition, device):
    output = {}
    for split, pairs in partition.items():
        examples = [load_example(case_dir, pose_path) for case_dir, pose_path in pairs]
        output[split] = {key: torch.stack([row[key] for row in examples]).to(device)
                         for key in ("images", "cameras", "pose", "transl")}
    return output


def reconstruct_joints(body, pose, transl):
    return fk_joints(pose, transl, body.rest_joints, body.joint_offsets,
                     body.parents, body.model_to_chair)


def modify_rgb(images, generator):
    # Appearance jitter preserves the calibrated geometry and labels.
    shape = (*images.shape[:2], 1, 1, 1)
    gain = torch.rand(shape, device=images.device, generator=generator) * .30 + .85
    offset = torch.rand(shape, device=images.device, generator=generator) * .20 - .10
    return (images * gain + offset).clamp(-1., 1.)


def infer(model, images, cameras, mean, scale, fixed_pose):
    value = model(images, cameras) * scale + mean
    return unpack_pose(value, fixed_pose)


def train_one(batches, body, mean, scale, fixed_pose, epochs, seed, device, camera_only):
    torch.manual_seed(seed)
    rng = torch.Generator(device=device).manual_seed(seed + 1)
    model = MultiViewPose().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.001)
    train, val = batches["train"], batches["validation"]
    native = pack_pose(train["pose"], train["transl"])
    target = (native - mean) / scale
    train_joints = reconstruct_joints(body, train["pose"], train["transl"])[:, EVAL_JOINTS]
    val_joints = reconstruct_joints(body, val["pose"], val["transl"])[:, EVAL_JOINTS]
    history = []
    best = None
    for epoch in range(1, epochs + 1):
        model.train()
        images = torch.zeros_like(train["images"]) if camera_only else modify_rgb(train["images"], rng)
        output = model(images, train["cameras"])
        q, t = unpack_pose(output * scale + mean, fixed_pose)
        joints = reconstruct_joints(body, q, t)[:, EVAL_JOINTS]
        loss_parameters = F.smooth_l1_loss(output, target)
        loss_joints = F.smooth_l1_loss(joints / .05, train_joints / .05)
        loss = loss_parameters + loss_joints
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        model.eval()
        with torch.no_grad():
            val_images = torch.zeros_like(val["images"]) if camera_only else val["images"]
            q, t = infer(model, val_images, val["cameras"], mean, scale, fixed_pose)
            predicted = reconstruct_joints(body, q, t)[:, EVAL_JOINTS]
            val_mm = 1000 * torch.linalg.vector_norm(predicted - val_joints, dim=-1).mean().item()
        history.append({"epoch": epoch, "training_loss": loss.item(), "validation_joint_mm": val_mm})
        if best is None or val_mm < best["validation_joint_mm"]:
            best = {"epoch": epoch, "validation_joint_mm": val_mm,
                    "model_state": {key: value.detach().cpu().clone()
                                    for key, value in model.state_dict().items()}}
    return best, history


def read_checkpoint(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint.get("format_version") != 1:
        raise ValueError("Unsupported pose initializer format")
    checkpoint_image_size(checkpoint)
    model = MultiViewPose().eval()
    model.load_state_dict(checkpoint["model_state"])
    return model, checkpoint


def predict_example(example, model, checkpoint):
    width, height = checkpoint_image_size(checkpoint)
    actual_height, actual_width = example["images"].shape[-2:]
    if (actual_width, actual_height) != (width, height):
        raise ValueError(f"Expected {width}x{height} images for this checkpoint, "
                         f"got {actual_width}x{actual_height}")
    images = example["images"][None]
    if checkpoint["camera_only"]:
        images = torch.zeros_like(images)
    with torch.inference_mode():
        q, t = infer(model, images, example["cameras"][None],
                     checkpoint["target_mean"], checkpoint["target_scale"], checkpoint["fixed_pose"])
    return q[0], t[0]


def run_training(project, output, epochs, seed, device):
    partition = pilot_partition(project)
    batches = prepare_batches({role: partition[role] for role in ("train", "validation")}, device)
    body = BodyModel(project / "model" / "smplx" / "SMPLX_NEUTRAL.npz").to(device)
    train = batches["train"]
    targets = pack_pose(train["pose"], train["transl"])
    mean = targets.mean(dim=0)
    floors = targets.new_tensor([0.025] * 66 + [0.008] * 3)
    scale = torch.maximum(targets.std(dim=0, unbiased=False), floors)
    fixed_pose = train["pose"].mean(dim=0)
    output.mkdir(parents=True, exist_ok=True)
    split = {role: [case.name for case, _ in pairs] for role, pairs in partition.items()}
    result = {"device": device, "epochs": epochs, "seed": seed,
              "split": split, "selection": "lowest validation chair-space 13-joint error",
              "target": "neutral SMPL-X root plus 21 body axis-angles and native translation",
              "input": "three calibrated 192x144 RGB views and K/R/t features",
              "geometry_in_training": "batched SMPL-X FK 13-joint coordinate loss",
              "runs": {}}
    for name in ("rgb", "camera_only"):
        started = perf_counter()
        best, history = train_one(batches, body, mean, scale, fixed_pose,
                                  epochs, seed, device, name == "camera_only")
        destination = output / name
        destination.mkdir(exist_ok=True)
        torch.save({"format_version": 1, "model_state": best["model_state"],
                    "target_mean": mean.cpu(), "target_scale": scale.cpu(),
                    "fixed_pose": fixed_pose.cpu(), "camera_only": name == "camera_only",
                    "image_size": DEFAULT_IMAGE_SIZE, "split": split,
                    "epoch": best["epoch"]}, destination / "weights.pt")
        write_json(destination / "curve.json", history)
        result["runs"][name] = {"epoch": best["epoch"],
                                "validation_joint_mm": best["validation_joint_mm"],
                                "seconds": perf_counter() - started}
        print(name, result["runs"][name], flush=True)
    write_json(output / "training.json", result)


def run_prediction(project, case, weights, output, refine):
    model, checkpoint = read_checkpoint(weights)
    example = load_example(case, image_size=checkpoint_image_size(checkpoint))
    q, t = predict_example(example, model, checkpoint)
    output.mkdir(parents=True, exist_ok=True)
    save_pose(output / "pose.npz", q.numpy(), t.numpy())
    body = BodyModel(project / "model" / "smplx" / "SMPLX_NEUTRAL.npz")
    with torch.inference_mode():
        v, j = body(q, t)
    np.savez_compressed(output / "mesh.npz", vertices=v.numpy(), faces=body.faces, joints_m=j.numpy())
    if refine:
        from .pose_eval import refine_prediction

        refine_prediction(project, case, q, t, output / "refined")
    print(f"Saved RGB pose estimate for {case.name} to {output}")


def run_evaluation(project, weights_dir, output):
    from .pose_eval import evaluate_predictions

    model, checkpoint = read_checkpoint(weights_dir / "rgb" / "weights.pt")
    camera_net, camera_checkpoint = read_checkpoint(weights_dir / "camera_only" / "weights.pt")
    test = pilot_partition(project)["test"]
    test_names = [case.name for case, _ in test]
    if test_names != checkpoint["split"]["test"] or checkpoint["split"] != camera_checkpoint["split"]:
        raise ValueError("Evaluation split does not match the saved training split")
    mean_q, mean_t = unpack_pose(checkpoint["target_mean"], checkpoint["fixed_pose"])
    image_size = checkpoint_image_size(checkpoint)
    camera_image_size = checkpoint_image_size(camera_checkpoint)
    samples = [("test", case, label) for case, label in test]
    stress = project / "data" / "cases" / "head_turn_001"
    if (stress / "reference" / "pose.npz").is_file():
        samples.append(("stress", stress, stress / "reference" / "pose.npz"))
    result = {"grouping": "head_turn_001 shares its underlying body with pilot_006",
              "split": checkpoint["split"], "test_cases": {}, "stress_cases": {}, "test_means": {}}
    for group, case, pose_path in samples:
        example = load_example(case, image_size=image_size)
        camera_example = example
        if camera_image_size != image_size:
            camera_example = load_example(case, image_size=camera_image_size)
        q, t = predict_example(example, model, checkpoint)
        c_q, c_t = predict_example(camera_example, camera_net, camera_checkpoint)
        data = evaluate_predictions(project, case, pose_path, q, t, mean_q, mean_t, output / case.name,
                                    camera_pose=c_q, camera_transl=c_t)
        result[f"{group}_cases"][case.name] = data
        print(case.name, {key: round(m["joint_mpjpe_mm"], 3)
                          for key, m in data["variants"].items()}, flush=True)
    results = list(result["test_cases"].values())
    for variant in results[0]["variants"]:
        result["test_means"][variant] = {
            name: float(np.mean([row["variants"][variant][name] for row in results]))
            for name in ("joint_mpjpe_mm", "mesh_mpvpe_mm", "pelvis_error_mm", "head_direction_error_deg")
        }
    write_json(output / "evaluation.json", result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for command in ("train", "predict", "evaluate"):
        sub = commands.add_parser(command)
        sub.add_argument("--project", type=Path, required=True)
        sub.add_argument("--output", type=Path, required=True)
        if command == "train":
            sub.add_argument("--epochs", type=int, default=100)
            sub.add_argument("--seed", type=int, default=2026)
            sub.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
        elif command == "evaluate":
            sub.add_argument("--weights-dir", type=Path, required=True)
        else:
            sub.add_argument("--case", type=Path, required=True)
            sub.add_argument("--weights", type=Path, required=True)
            sub.add_argument("--refine", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    if args.command == "train":
        if args.epochs <= 0 or (args.device == "cuda" and not torch.cuda.is_available()):
            parser.error("Expect positive epochs and an available training device")
        run_training(args.project.resolve(), args.output.resolve(), args.epochs, args.seed, args.device)
    elif args.command == "evaluate":
        run_evaluation(args.project.resolve(), args.weights_dir.resolve(), args.output.resolve())
    else:
        run_prediction(args.project.resolve(), args.case.resolve(), args.weights.resolve(),
                       args.output.resolve(), args.refine)


if __name__ == "__main__":
    main()
