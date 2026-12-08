"""Optional runtime-only reliability weighting for the four-view G1 fit."""

import argparse
from functools import partial
from itertools import combinations
from pathlib import Path

import numpy as np
import torch

from azimuth.training.reliability import FEATURE_NAMES, feature_rows, vector
from azimuth.training.train import probabilities
from ..asset_contract import sha256
from ..assets.roundtrip import read_json
from ..observations.keypoints import POINT_NAMES
from .coarse import fit_arm


FEATURES = (*FEATURE_NAMES, "valid_view_fraction")
SCHEMA = "azimuth-l5-view-reliability/1"


def view_features(cameras, xy, confidence, valid):
    values = np.full((*valid.shape, len(FEATURES)), np.nan)
    for joint, name in enumerate(POINT_NAMES):
        visible = np.flatnonzero(valid[:, joint])
        samples = {i: [] for i in visible}
        for indices in combinations(visible, 3):
            selected = [cameras[i] for i in indices]
            views = {cameras[i].id: {name: dict(valid=True, pixel=xy[i, joint],
                                                visibility=confidence[i, joint], presence=None)}
                     for i in indices}
            rows = feature_rows(selected, views, name)
            for i in indices:
                if cameras[i].id in rows:
                    samples[i].append(vector(rows[cameras[i].id]))
        for i, rows in samples.items():
            if rows:
                values[i, joint] = [*np.median(rows, axis=0), len(visible) / len(cameras)]
    return values


def weights_for_views(cameras, xy, confidence, valid, predict):
    features = view_features(cameras, xy, confidence, valid)
    usable = valid & np.isfinite(features).all(axis=-1)
    weights = confidence.copy()
    applied = np.zeros(valid.shape, dtype=bool)
    if usable.any():
        predicted = np.asarray(predict(features[usable]), dtype=float)
        if predicted.shape != (int(usable.sum()),):
            raise ValueError("Expected one reliability score per usable observation")
        good = np.isfinite(predicted)
        usable_rows = np.flatnonzero(usable)
        applied.flat[usable_rows[good]] = True
        weights[applied] *= np.clip(predicted[good], .05, 1.)
    return weights, dict(
        eligible=int(valid.sum()), applied=int(applied.sum()), fallback=int((valid & ~applied).sum()),
        missing=int((~valid).sum()), no_features=int((valid & ~usable).sum()),
        invalid_prediction=int((usable & ~applied).sum()),
        view_ids=[cam.id for cam in cameras], point_names=list(POINT_NAMES),
        values=np.where(valid, weights, 0.).tolist(), weighted_mask=applied.tolist())


def load_predictor(checkpoint):
    doc = read_json(checkpoint)
    if doc.get("schema") != SCHEMA or doc.get("feature_names") != list(FEATURES):
        raise ValueError("Wrong geometry reliability checkpoint contract")
    for key in ("mean", "scale", "weights"):
        values = np.asarray(doc[key], dtype=float)
        if values.shape != (len(FEATURES),) or not np.isfinite(values).all():
            raise ValueError(f"Invalid checkpoint {key}")
    if min(doc["scale"]) <= 0 or not np.isfinite(float(doc["bias"])):
        raise ValueError("Invalid checkpoint scale or bias")

    def use(cameras, xy, confidence, valid):
        weights, trace = weights_for_views(cameras, xy, confidence, valid, partial(probabilities, doc))
        trace["checkpoint_sha256"] = sha256(checkpoint)
        return weights, trace

    return use


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("observations", "template", "checkpoint", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    use = load_predictor(args.checkpoint)
    args.output.mkdir(parents=True, exist_ok=False)
    return 0 if fit_arm(args.observations, args.template, args.output, weight_views=use)["status"] == "fit" else 1


if __name__ == "__main__":
    raise SystemExit(main())
