"""Evaluate a three-view input with Unified v1 and its optional CAD refiner."""

from argparse import ArgumentParser
from hashlib import file_digest, sha256
import json
from pathlib import Path

import numpy as np
import torch

from unified_v1 import UnifiedV1, load_evidence_cache, verify_manifest

from .geometry_refiner import GeometryRefiner


def _receipt(before, output, manifest):
    with output.open('rb') as stream:
        archive_hash = file_digest(stream, 'sha256').hexdigest()
    manifest_bytes = json.dumps(manifest, sort_keys=True, separators=(',', ':')).encode('utf-8')
    source_hashes = {}
    for name in ('contact_geometry.py', 'geometry_refiner.py', 'lower_refiner.py', 'upper_refiner.py'):
        source_hashes[name] = sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
    return {
        'schema_version': 1,
        'input_identity': before['input_identity'],
        'evidence_identity': before['evidence_identity'],
        'asset_versions': {
            'unified_v1_manifest_canonical_sha256': sha256(manifest_bytes).hexdigest(),
            'smplx_neutral_sha256': manifest['external_neutral_template']['sha256'],
            'geometry_refiner': 'v2',
            'geometry_refiner_sources_sha256': source_hashes,
        },
        'coordinates': {
            'pose': 'smplx_native_local_axis_angle_rad',
            'translation': 'smplx_native_xyz_m',
            'packed': 'first_22_local_axis_angle_rad_then_native_translation_m',
            'vertices_and_joints': 'furniture_xyz_m',
            'furniture_from_native': '(-x,z,y)',
        },
        'npz': {
            'filename': output.name, 'sha256': archive_hash,
            'stages': {'v1_': 'unified_v1', 'refined_': 'geometry_refiner_v2_selected'},
            'shared_faces': 'smplx_neutral_indexed_topology',
        },
    }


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
    if args.cache_key is not None and args.cache is None:
        parser.error('--cache-key requires --cache')
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    manifest = verify_manifest()
    baseline_model = UnifiedV1()
    refiner = GeometryRefiner(baseline_model)
    cache = load_evidence_cache(args.cache, args.cache_key) if args.cache else None
    before = baseline_model.predict(args.views, args.furniture, camera_ids=args.camera_ids, evidence=cache)
    asset = json.loads(args.furniture.read_text(encoding='utf-8-sig'))
    canonical_cad = json.dumps(asset, sort_keys=True, separators=(',', ':'), allow_nan=False)
    if sha256(canonical_cad.encode('utf-8')).hexdigest() != before['input_identity']['cad_sha256']:
        raise ValueError('Furniture descriptor changed between inference and refinement')
    after = refiner.refine(before, asset, before['evidence'])
    arrays = {f'{label}_{name}': result[name].numpy()
              for label, result in (('v1', before), ('refined', after))
              for name in ('pose', 'translation', 'packed', 'vertices', 'joints')}
    with args.output.open('xb') as destination:
        np.savez_compressed(destination, faces=baseline_model.body.faces, **arrays)
    trace = {**after['refiner_trace'], 'receipt': _receipt(before, args.output, manifest)}
    with args.trace.open('x', encoding='utf-8') as destination:
        json.dump(trace, destination, indent=2, ensure_ascii=False, allow_nan=False)
        destination.write('\n')


if __name__ == '__main__':
    main()
