"""Extract frozen single-image Multi-HMR and DINO features in the CUDA environment."""

import argparse
import importlib.util
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image

from .p5b_route_b import _ASSETS, _HMR_SHA, _stage


def extract(root, requests, model_path):
    import json
    import torch
    from torch.nn import functional as F

    directory = root / "frozen"
    directory.mkdir(exist_ok=True)
    worker_path = _stage(directory, "research/interaction_generation/p2e_multihmr_worker.py", _HMR_SHA)
    spec = importlib.util.spec_from_file_location("locked_hmr_worker", worker_path)
    worker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(worker)
    worker.deny_network()
    torch, model, normalize, runtime = worker._resolve_runtime(_ASSETS, model_path, "cuda")
    generator = torch.Generator().manual_seed(711)
    projection = torch.randn(384, 48, generator=generator, device="cpu").to("cuda") / np.sqrt(384.)
    feature = []
    hook = model.backbone.register_forward_hook(lambda module, inputs, output: feature.append(output.detach()))
    records = []
    started = perf_counter()
    try:
        for row in requests:
            path = directory / (row["id"] + ".npz")
            receipt = directory / (row["id"] + ".json")
            if receipt.exists() and path.exists():
                prediction = json.loads(receipt.read_text(encoding="utf-8"))
                if prediction.get("rgb_sha256") == row["rgb_sha256"] and prediction.get("K") == row["K"]:
                    records.append(prediction)
                    continue
            request = worker._prepare_request(row, root)
            prediction = {**request["metadata"], **worker._infer(torch, model, normalize, request, "fp32")}
            tokens = feature.pop()[0].float()
            width = int(np.sqrt(len(tokens)))
            if len(tokens) != width ** 2 or tokens.shape[-1] != projection.shape[0]:
                raise ValueError(f"Unexpected frozen DINO token layout: {tokens.shape}.")
            dense = (tokens @ projection).reshape(width, width, -1).permute(2, 0, 1)[None]
            dense = F.avg_pool2d(dense, kernel_size=2)[0].cpu().numpy()
            np.savez_compressed(path, dense=dense.astype(np.float16), map=request["transform"])
            receipt.write_text(json.dumps(prediction, allow_nan=False), encoding="utf-8")
            records.append(prediction)
    finally:
        hook.remove()
    (root / "frozen-runtime.json").write_text(json.dumps(
        dict(runtime=runtime, wall_s=perf_counter() - started, frames=len(records)), indent=2), encoding="utf-8")


def main():
    import json

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    manifest = json.loads((root / "runtime/manifest.json").read_text(encoding="utf-8"))
    requests = [
        dict(id=row["id"], image=str(root / "runtime" / (row["id"] + ".png")),
             rgb_sha256=row["rgb_sha256"], **{key: row["camera"][key] for key in ("K", "width", "height")})
        for row in manifest["rows"]
    ]
    extract(root, requests, Path(manifest["model"]))


if __name__ == "__main__":
    main()
