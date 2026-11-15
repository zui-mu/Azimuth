"""Train a logistic reliability model using fixed, grouped training data."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from ..case import read_json, write_json
from .reliability import FEATURE_NAMES, vector


def matrix(rows, device):
    x = torch.tensor([vector(row["features"]) for row in rows], dtype=torch.float32, device=device)
    y = torch.tensor([row["label"] for row in rows], dtype=torch.float32, device=device)
    return x, y


def binary_metrics(probabilities, labels, threshold):
    decision = probabilities >= threshold
    positive = labels == 1
    tp = int(np.count_nonzero(decision & positive))
    fp = int(np.count_nonzero(decision & ~positive))
    fn = int(np.count_nonzero(~decision & positive))
    tn = int(np.count_nonzero(~decision & ~positive))
    return {"count": tp+fp+fn+tn, "accuracy": (tp+tn)/len(labels),
            "precision": tp/max(1,tp+fp), "recall": tp/max(1,tp+fn),
            "f1": 2*tp/max(1,2*tp+fp+fn), "tp": tp, "fp": fp, "fn": fn, "tn": tn}


def probabilities(checkpoint, features):
    x = np.asarray(features, dtype=float)
    standardized = (x - checkpoint["mean"]) / checkpoint["scale"]
    logits = np.clip(standardized @ checkpoint["weights"] + checkpoint["bias"], -40, 40)
    return 1 / (1 + np.exp(-logits))


def train(features_path, output, device, seed, epochs):
    bundle = read_json(features_path)
    if bundle["feature_names"] != list(FEATURE_NAMES):
        raise ValueError("Unexpected feature order")
    rows = {name: [row for row in bundle["rows"] if row["split"] == name]
            for name in ("train", "validation", "test")}
    if any({row["label"] for row in subset} != {0, 1} for subset in rows.values()):
        raise ValueError("Each split needs both reliable and unreliable examples")
    pose_sets = [{row["pose_id"] for row in subset} for subset in rows.values()]
    if len(set.union(*pose_sets)) != sum(map(len, pose_sets)):
        raise ValueError("A pose appears in multiple splits")
    torch.manual_seed(seed)
    x, y = matrix(rows["train"], device)
    vx, vy = matrix(rows["validation"], device)
    mean, scale = x.mean(0), x.std(0, unbiased=False)
    scale = torch.where(scale < 1e-6, torch.ones_like(scale), scale)
    x, vx = (x-mean)/scale, (vx-mean)/scale
    model = torch.nn.Linear(x.shape[1], 1).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=.03, weight_decay=.001)
    loss_fn = torch.nn.BCEWithLogitsLoss()
    history, best = [], None
    for epoch in range(1, epochs+1):
        optimizer.zero_grad()
        train_loss = loss_fn(model(x).squeeze(-1), y)
        train_loss.backward()
        optimizer.step()
        with torch.no_grad():
            val_loss = loss_fn(model(vx).squeeze(-1), vy).item()
        history.append({"epoch": epoch, "train_loss": train_loss.item(), "validation_loss": val_loss})
        if best is None or val_loss < best[0]:
            best = val_loss, epoch, model.weight.detach().flatten().cpu().tolist(), model.bias.item()
    checkpoint = {"feature_names": list(FEATURE_NAMES), "mean": mean.cpu().tolist(),
                  "scale": scale.cpu().tolist(), "weights": best[2], "bias": best[3]}
    val_x = [vector(row["features"]) for row in rows["validation"]]
    val_y = np.array([row["label"] for row in rows["validation"]])
    score = probabilities(checkpoint, val_x)
    threshold = max(np.linspace(.2, .8, 25), key=lambda t:
                    (binary_metrics(score, val_y, t)["f1"], -abs(t - .5)))
    checkpoint["threshold"] = float(threshold)
    checkpoint["best_epoch"] = best[1]
    checkpoint["training_feature_sha256"] = hashlib.sha256(features_path.read_bytes()).hexdigest()
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "weights.json", checkpoint)
    write_json(output / "curve.json", history)
    loaded = read_json(output / "weights.json")
    assert np.array_equal(probabilities(loaded, val_x), score)
    test_x = [vector(row["features"]) for row in rows["test"]]
    test_y = np.array([row["label"] for row in rows["test"]])
    result = {"device": device, "torch_version": torch.__version__, "seed": seed,
              "pose_count_by_split": dict(zip(rows, map(len, pose_sets))),
              "best_epoch": best[1], "validation_loss": best[0],
              "threshold": float(threshold),
              "validation": binary_metrics(score, val_y, threshold),
              "test": binary_metrics(probabilities(loaded, test_x), test_y, threshold)}
    write_json(output / "training_metrics.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", choices=("cpu","cuda"), default="cpu")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--epochs", type=int, default=120)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable to the installed PyTorch")
    print(json.dumps(train(args.features, args.output, args.device, args.seed, args.epochs), indent=2))


if __name__ == "__main__":
    main()

