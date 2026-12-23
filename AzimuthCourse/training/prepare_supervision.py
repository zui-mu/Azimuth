"""Build Local or Regression data and guard declarations, without an optimizer."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import torch

from azimuth.contracts import project_root, validate_output_path
from azimuth.core.assets import configure_asset_root
from training.datasets.local_correction_dataset import load_rows, receipts, validate_split_identity


def prepare(args):
    root = project_root()
    stage = args.stage1_root.resolve()
    if args.model == "local":
        from training.train_local import _config
        config, _ = _config()
        paths = [stage/"data"/split for split in ("train", "validation")]
        train, dev = [load_rows(path, data_root=root) for path in paths]
        return dict(config=config, overlap=validate_split_identity(train, dev),
                    train=receipts(paths[0]), validation=receipts(paths[1]))

    from training.train_regression import (EXPECTED_LOWER_SHA256, _fit_config, load_datasets,
                                           sampling_identity, make_protocol_guard, read)
    if not (args.initializer and args.manifest and args.evidence_root):
        raise ValueError("Regression requires initializer, manifest and evidence root")
    digest = sha256(args.initializer.read_bytes()).hexdigest()
    if digest != EXPECTED_LOWER_SHA256:
        raise ValueError("Expected frozen lower-body initializer")
    data, _, identity = load_datasets(stage1_root=stage, manifest=args.manifest,
                                      data_root=root, evidence_root=args.evidence_root, verify=True)
    assets = {s.furniture:read(s.furniture) for rows in data.values() for s in rows}
    return dict(initializer=dict(sha256=digest), config=_fit_config()[0], data=identity,
                sampling=sampling_identity(data), development_evaluator=make_protocol_guard(data, assets))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=("local", "regression"))
    parser.add_argument("--stage1-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    for key in ("manifest", "initializer", "evidence-root"):
        parser.add_argument("--"+key, type=Path)
    args = parser.parse_args()
    configure_asset_root(None)
    torch.set_num_threads(4)
    path = validate_output_path(args.output)
    doc = dict(status="DRAFT", model_name=args.model, real_updates=0, **prepare(args))
    with path.open("x", encoding="utf8") as file:
        json.dump(doc, file, indent=2, allow_nan=False, default=str)


if __name__ == "__main__":
    main()
