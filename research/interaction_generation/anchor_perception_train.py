"""Train and lock an opt-in contact head with cached image-only features."""

import argparse
from collections import defaultdict
from hashlib import file_digest
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from .anchor_perception import AnchorHead, GRID, PARTS, localization_loss


SURFACE_COUNT = 6
KEYPOINTS = (9, 10, 15, 16, 11)
ROOT = Path(__file__).resolve().parents[2]


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def sha(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def detect(root, rows):
    from unified_v1._core.dwpose import DWPose

    cv2.setNumThreads(1)
    detector = DWPose(ROOT / "research/unified_v1/assets")
    path = root / "detections.json"
    cache = read(path) if path.exists() else {}
    for row in rows:
        key = row["id"]
        if key in cache and cache[key]["sha"] == row["rgb_sha256"]:
            continue
        image = root / "runtime" / (key + ".png")
        if sha(image) != row["rgb_sha256"]:
            raise ValueError(f"Input changed: {key}")
        prediction = detector.infer(cv2.imread(str(image)))
        cache[key] = dict(sha=row["rgb_sha256"], detection=None if prediction is None
                          else [array.tolist() for array in prediction])
        if len(cache) % 16 == 0:
            write(path, cache)
            print(f"DWPose cache {len(cache)}", flush=True)
    write(path, cache)


def crop_spec(detection, rng=None):
    xy, scores, box = (np.asarray(item, dtype=np.float32) for item in detection)
    width, height = box[2:] - box[:2]
    sides = np.array([.15, .15, .14, .14, .23]) * max(height, width)
    points = xy[list(KEYPOINTS)].copy() + .5
    points[-1] = (xy[11] + xy[12]) * .5 + .5
    if rng is not None:
        points += rng.uniform(-.15, .15, points.shape) * (2 * sides[:, None])
    return points - sides[:, None], 2 * sides, xy, scores


def example(root, row, detection, label=None, rng=None):
    part_count = len(PARTS)
    key = row["id"]
    if detection is None:
        return None
    rgb = cv2.imread(str(root / "runtime" / f"{key}.png"))[:, :, ::-1].astype(np.float32) / 255
    with np.load(root / "runtime" / f"{key}.npz", allow_pickle=False) as data:
        surface_map = data["surface"]
        depth = np.minimum(data["depth"], 10) / 10
        normal = data["normal"]
    with np.load(root / "frozen" / f"{key}.npz", allow_pickle=False) as data:
        dense = data["dense"].astype(np.float32)
        transform = data["map"]
    hmr = read(root / "frozen" / f"{key}.json")
    hmr_ok = hmr["status"] == "ok"
    q = np.asarray(hmr["pose_native"], np.float32) if hmr_ok else np.zeros((55, 3), np.float32)
    root_cam = np.asarray(hmr["root_translation_camera_m"], np.float32) if hmr_ok else np.zeros(3, np.float32)
    origin, extent, keypoints, scores = crop_spec(detection, rng)
    h, w = rgb.shape[:2]
    context = np.r_[dense.mean((1, 2)), q[:22].ravel() / np.pi, root_cam / 10,
                    (keypoints[:17] / [w, h]).clip(-2, 2).ravel(), scores[:17], hmr_ok].astype(np.float32)
    local, heat, valid_heat, candidate = [], [], [], []
    bounds = (np.arange(GRID, dtype=np.float32) + .5) / GRID
    for i in range(part_count):
        axis_x, axis_y = [np.float32(start + bounds * extent[i]) for start in origin[i]]
        xx, yy = np.meshgrid(axis_x, axis_y)
        # Native projection starts at the image corner. OpenCV indexes pixel centres.
        x, y = xx - .5, yy - .5
        values = [
            cv2.remap(layer, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
            for layer in (rgb, depth, normal)
        ]
        surface = cv2.remap(surface_map, x, y, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT)
        candidate.append(np.isin(np.arange(SURFACE_COUNT), np.r_[0, np.unique(surface)]))
        # The frozen letterbox transform maps native pinhole pixels to the model image.
        fx = np.float32((transform[0, 0] * xx + transform[0, 2]) / 672 * dense.shape[2] - .5)
        fy = np.float32((transform[1, 1] * yy + transform[1, 2]) / 672 * dense.shape[1] - .5)
        visual = cv2.remap(dense.transpose(1, 2, 0), fx, fy, cv2.INTER_LINEAR)
        local.append(np.dstack([*values, np.eye(SURFACE_COUNT, dtype=np.float32)[surface], visual]).transpose(2, 0, 1))
        if label is not None:
            part = label["parts"][i]
            points = np.asarray(part["skin_uv"], dtype=np.float32).reshape(-1, 2)
            target = np.zeros((GRID, GRID), np.float32)
            for px, py in points:
                target = np.maximum(target, np.exp(-((xx - px) ** 2 + (yy - py) ** 2)
                                                   / (2 * max(1.5, extent[i] / GRID) ** 2)))
            heat.append(target)
            valid_heat.append(part["heat_supervised"] and (part["observed"] == 1 or target.max() >= .4))
    arrays = dict(local=np.asarray(local), context=np.repeat(context[None], part_count, axis=0),
                  crop_origin=origin, crop_size=extent, candidates=np.asarray(candidate))
    if label is not None:
        arrays.update(visibility=np.array([p["visibility"] for p in label["parts"]]),
                      relation=np.array([p["observed"] for p in label["parts"]]),
                      surface=np.array([p["surface"] for p in label["parts"]]),
                      heat=np.asarray(heat), valid_heat=np.asarray(valid_heat))
    return arrays


def build_cache(root, rows, labels):
    detections = read(root / "detections.json")
    output = root / "features"
    output.mkdir(exist_ok=True)
    counts = defaultdict(int)
    for i, row in enumerate(rows):
        key = row["id"]
        if detections[key]["detection"] is None:
            counts["missing_detection"] += 1
            continue
        counts[row["split"]] += 1
        target = (output / (key + ".npz"))
        if target.exists():
            continue
        values = example(root, row, detections[key]["detection"], labels[key])
        if row["split"] == "train":
            rng = np.random.default_rng(row["seed"] + row["slot"] * 100001)
            jitter = example(root, row, detections[key]["detection"], labels[key], rng)
            values.update({name + "_jitter": value for name, value in jitter.items()})
        values["local"] = values["local"].astype(np.float16)
        if "local_jitter" in values:
            values["local_jitter"] = values["local_jitter"].astype(np.float16)
        np.savez_compressed(target, **values)
        if (i + 1) % 32 == 0:
            print(f"Feature cache {i + 1}/{len(rows)}", flush=True)
    write(root / "feature-counts.json", dict(counts))


def collate(root, rows, device, rng=None):
    values = defaultdict(list)
    for row in rows:
        with np.load(root / "features" / (row["id"] + ".npz"), allow_pickle=False) as saved:
            suffix = "_jitter" if rng is not None and rng.random() < .5 else ""
            for name in ("local", "context", "visibility", "relation", "surface", "heat", "valid_heat"):
                values[name].append(saved[name + suffix])
    return {name: torch.as_tensor(np.concatenate(arrays), device=device)
            for name, arrays in values.items()}


def heads(model, batch):
    parts = torch.arange(batch["local"].shape[0], device=batch["local"].device) % len(PARTS)
    return model(batch["local"].float(), batch["context"].float(), parts)


def loss_for(prediction, batch):
    loss = sum(F.cross_entropy(prediction[name].float(), batch[name].long())
               for name in ("visibility", "relation", "surface"))
    return loss + localization_loss(prediction["heat"], batch["heat"], batch["valid_heat"])


def quality(predictions, threshold):
    totals = defaultdict(int)
    pixels = []
    for pred, batch in predictions:
        probability = pred["relation"].float().softmax(-1)
        anchors = (probability.argmax(-1) == 0) & (probability[:, 0] >= threshold)
        correct = pred["surface"].argmax(-1) == batch["surface"]
        positive, clear = batch["relation"] == 0, batch["relation"] == 1
        totals["clearance"] += int(clear.sum())
        totals["touch"] += int(positive.sum())
        totals["false_attach"] += int((anchors & clear).sum())
        totals["accepted_touch"] += int((anchors & positive).sum())
        totals["matched_touch"] += int((anchors & positive & correct).sum())
        for p, gt in zip(pred["heat"][positive & batch["valid_heat"]], batch["heat"][positive & batch["valid_heat"]]):
            location = int(p.argmax())
            points = torch.nonzero(gt >= .75)
            if len(points):
                pixels.append(float(torch.linalg.norm(points.float() - torch.tensor(
                    [location // GRID, location % GRID], device=points.device), dim=1).min()))
    return dict(totals, heat_grid_median=float(np.median(pixels)) if pixels else None, threshold=threshold)


def value(metric):
    recall = metric.get("matched_touch", 0) / max(1, metric.get("touch", 0))
    false = metric.get("false_attach", 0) / max(1, metric.get("clearance", 0))
    heat = metric["heat_grid_median"] if metric["heat_grid_median"] is not None else GRID
    return recall - 2 * false - .25 * heat / GRID


def batches(rows):
    pair = defaultdict(list)
    for row in rows:
        pair[row["source"], row["view"], row["slot"]].append(row)
    return list(pair.values())


def validate_manifest(rows):
    partitions = defaultdict(set)
    for row in rows:
        partitions[row["source"]].add(row["split"])
    if any(len(split) != 1 for split in partitions.values()):
        raise ValueError("A source group crosses a data split.")
    if len({row["id"] for row in rows}) != len(rows):
        raise ValueError("Duplicate input ID.")


def train(root, rows, *, steps, max_seconds, allow_incomplete=False):
    if not torch.cuda.is_available():
        raise RuntimeError("Training requires the local CUDA environment.")
    torch.manual_seed(1701)
    rng = np.random.default_rng(1701)
    indexed = defaultdict(list)
    for row in rows:
        if (root / "features" / (row["id"] + ".npz")).is_file():
            indexed[row["split"]].append(row)
    train_pairs = [pair for pair in batches(indexed["train"]) if len(pair) == 2]
    if (not train_pairs or not indexed["validation"]
            or (not allow_incomplete and len({(row["kind"], row["family"])
                                              for pair in train_pairs for row in pair}) != 4)):
        raise ValueError("Insufficient detected action pairs for training and validation.")
    starter = collate(root, train_pairs[0], "cuda")
    config = dict(channels=starter["local"].shape[1], context=starter["context"].shape[1], surfaces=SURFACE_COUNT)

    def initialize():
        model = AnchorHead(**config).cuda()
        return model, torch.optim.AdamW(model.parameters(), lr=3e-4)

    model, optimizer = initialize()
    start = perf_counter()
    smoke_pairs = [pair for pair in train_pairs if pair[0]["slot"] == 0]
    smoke_rows = [row for pair in smoke_pairs[:4] for row in pair] or train_pairs[0]
    smoke = collate(root, smoke_rows, "cuda")
    initial = float(loss_for(heads(model, smoke), smoke).item())
    after = initial
    for _ in range(100):
        optimizer.zero_grad(set_to_none=True)
        loss = loss_for(heads(model, smoke), smoke)
        loss.backward()
        optimizer.step()
        after = float(loss.item())
        if perf_counter() - start > 60:
            break
    metrics = quality([(heads(model, smoke), smoke)], .5)
    write(root / "training-smoke.json", dict(before=initial, after=after,
          elapsed_s=perf_counter()-start, label_quality=metrics, device=torch.cuda.get_device_name()))
    if (after >= initial * .7 or not metrics.get("accepted_touch")
            or metrics.get("false_attach", 0) >= max(1, metrics.get("clearance", 0))
            or (metrics.get("heat_grid_median") is None or metrics["heat_grid_median"] > 6)):
        raise RuntimeError("Smoke did not learn touch, clearance and localization. See training-smoke.json.")
    torch.manual_seed(1701)
    model, optimizer = initialize()
    scaler = torch.amp.GradScaler("cuda")
    history, best = [], -np.inf
    torch.cuda.reset_peak_memory_stats()
    for step in range(steps):
        available = [p for p in train_pairs if p[0]["slot"] <= 1] if step < .30 * steps else train_pairs
        selected = available[int(rng.integers(len(available)))]
        data = collate(root, selected, "cuda", rng)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.float16):
            loss = loss_for(heads(model, data), data)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        timed_out = perf_counter() - start >= max_seconds
        if (step + 1) % 48 == 0 or step == steps - 1 or timed_out:
            model.eval()
            prediction = []
            with torch.inference_mode():
                for i in range(0, len(indexed["validation"]), 4):
                    batch = collate(root, indexed["validation"][i:i + 4], "cuda")
                    prediction.append((heads(model, batch), batch))
            metric = max((quality(prediction, p) for p in (.35, .45, .55, .65, .75)), key=value)
            score = value(metric)
            history.append(dict(step=step + 1, loss=float(loss.item()), validation=metric, score=score,
                                wall_s=perf_counter()-start, peak_vram_bytes=torch.cuda.max_memory_allocated()))
            if score > best:
                filename = "diagnostic.pt" if allow_incomplete else "best.pt"
                torch.save(dict(model={key: tensor.cpu() for key, tensor in model.state_dict().items()},
                                config=config, threshold=metric["threshold"], validation=metric, step=step + 1,
                                manifest_sha=sha(root / "runtime/manifest.json")), root / filename)
                best = score
            write(root / "training-history.json", history)
            print(history[-1], flush=True)
            model.train()
            if timed_out:
                break


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("detect", "features", "train"))
    parser.add_argument("root", type=Path)
    parser.add_argument("--steps", type=int, default=576)
    parser.add_argument("--max-seconds", type=float, default=9000)
    parser.add_argument("--development-probe", action="store_true")
    args = parser.parse_args()
    manifest = read(args.root / "runtime/manifest.json")
    rows = manifest["rows"]
    if args.step != "detect":
        validate_manifest(rows)
        if manifest["complete"] and (len(rows) != 384
                or [sum(row["split"] == split for row in rows)
                    for split in ("train", "validation", "blind")] != [192, 96, 96]):
            raise ValueError("Manifest does not meet the registered 192/96/96 split.")
    if args.step == "detect":
        detect(args.root, rows)
    elif args.step == "features":
        labels = {label["id"]: label for label in read(args.root / "score/labels.json")}
        build_cache(args.root, rows, labels)
    elif manifest["complete"] or args.development_probe:
        train(args.root, rows, steps=args.steps, max_seconds=args.max_seconds,
              allow_incomplete=not manifest["complete"])
    else:
        raise RuntimeError("The registered dataset has incomplete certified pair quotas.")


if __name__ == "__main__":
    main()
