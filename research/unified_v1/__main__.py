"""Command line entry for the independent v1 reference inference."""

from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np
import torch

from .evidence_contract import load_evidence_cache, save_evidence_cache
from .manifest import verify_manifest
from .runtime import UnifiedV1


def main():
    parser = ArgumentParser(description="Reconstruct one SMPL-X mesh with Azimuth Unified v1.")
    parser.add_argument("--views", type=Path, help="Directory containing cameras.json and RGB views")
    parser.add_argument("--furniture", type=Path, help="Registered Azimuth furniture descriptor JSON")
    parser.add_argument("--camera-id", action="append", dest="camera_ids", help="Repeat in triplet order")
    parser.add_argument("--smplx", type=Path, help="Path to the required neutral SMPL-X NPZ")
    cache_modes = parser.add_mutually_exclusive_group()
    cache_modes.add_argument("--cache", type=Path, help="Read a source-bound geometric evidence cache")
    cache_modes.add_argument("--write-cache", type=Path, help="Save freshly computed evidence to a new .pt file")
    parser.add_argument("--cache-key", help="Select or name a case in the evidence cache")
    parser.add_argument("--output", type=Path, help="New NPZ path for pose, translation, vertices and faces")
    parser.add_argument("--verify-only", action="store_true", help="Verify packaged files and template, then exit")
    args = parser.parse_args()
    if not args.verify_only:
        if args.views is None or args.furniture is None or args.output is None:
            parser.error("--views, --furniture, and --output are required for reconstruction")
        if args.output.suffix.lower() != ".npz":
            parser.error("--output must end with .npz")
        if args.camera_ids is not None and len(args.camera_ids) != 3:
            parser.error("--camera-id must be supplied three times")
        if args.cache_key is not None and args.cache is None and args.write_cache is None:
            parser.error("--cache-key requires --cache or --write-cache")
        if args.write_cache is not None and (args.write_cache.suffix.lower() != ".pt" or args.write_cache.exists()):
            parser.error("--write-cache must be a new .pt path")
    receipt = verify_manifest(smplx_path=args.smplx)
    if args.verify_only:
        print(f"Verified {len(receipt['files']) + 1} files")
        return
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    model = UnifiedV1(smplx_path=args.smplx)
    evidence = load_evidence_cache(args.cache, args.cache_key) if args.cache else None
    result = model.predict(args.views, args.furniture, camera_ids=args.camera_ids, evidence=evidence)
    arrays = {key: result[key].numpy() for key in ("pose", "translation", "packed", "vertices", "joints")}
    with args.output.open("xb") as stream:
        np.savez_compressed(stream, **arrays, faces=model.body.faces)
    if args.write_cache is not None:
        save_evidence_cache(args.write_cache, result["evidence"],
                            result["input_identity"]["fingerprint"], args.cache_key)
    print(json.dumps(dict(output=str(args.output.resolve()), route=result["trace"]["route"],
                          active=result["trace"]["active"], input_identity=result["input_identity"],
                          evidence_identity=result["evidence_identity"]), ensure_ascii=False))


if __name__ == "__main__":
    main()
