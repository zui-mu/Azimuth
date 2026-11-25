"""Evaluate a three-view input with Unified v1 and its optional CAD refiner."""

from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np
import torch

from unified_v1 import UnifiedV1, load_evidence_cache, verify_manifest

from .geometry_refiner import GeometryRefiner


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--views', type=Path, required=True)
    parser.add_argument('--furniture', type=Path, required=True)
    parser.add_argument('--camera-id', action='append', dest='camera_ids')
    parser.add_argument('--cache', type=Path)
    parser.add_argument('--cache-key')
    parser.add_argument('--output', type=Path, required=True, help='New comparison NPZ')
    parser.add_argument('--trace', type=Path, required=True, help='New decision JSON')
    args = parser.parse_args()
    if args.output.suffix != '.npz' or args.trace.suffix != '.json':
        parser.error('The output must be a new .npz and the trace a new .json')
    if args.output.exists() or args.trace.exists():
        parser.error('The comparison and trace files must both be new')
    if args.camera_ids is not None and len(args.camera_ids) != 3:
        parser.error('--camera-id must occur three times')
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    verify_manifest()
    baseline_model = UnifiedV1()
    refiner = GeometryRefiner(baseline_model)
    cache = load_evidence_cache(args.cache, args.cache_key) if args.cache else None
    before = baseline_model.predict(args.views, args.furniture, camera_ids=args.camera_ids, evidence=cache)
    asset = json.loads(args.furniture.read_text(encoding='utf-8-sig'))
    after = refiner.refine(before, asset, before['evidence'])
    arrays = {f'{label}_{name}': result[name].numpy()
              for label, result in (('v1', before), ('refined', after))
              for name in ('pose', 'translation', 'packed', 'vertices', 'joints')}
    with args.output.open('xb') as destination:
        np.savez_compressed(destination, faces=baseline_model.body.faces, **arrays)
    with args.trace.open('x', encoding='utf-8') as destination:
        json.dump(after['refiner_trace'], destination, indent=2, ensure_ascii=False, allow_nan=False)
        destination.write('\n')


if __name__ == '__main__':
    main()
