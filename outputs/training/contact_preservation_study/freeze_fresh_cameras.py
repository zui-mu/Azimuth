"""Freeze a camera-only transfer check for the six existing test poses."""

import argparse
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path

import numpy as np
from PIL import Image


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def triple_cameras(triples):
    return {camera for triple in triples for camera in triple}


def frame_geometry(record, mesh_vertices):
    local = mesh_vertices @ np.asarray(record['R']).T + np.asarray(record['t'])
    minimum_depth = float(local[..., 2].min())
    if minimum_depth <= 0:
        return None
    homogeneous = local @ np.asarray(record['K']).T
    pixels = homogeneous[..., :2] / homogeneous[..., 2:]
    lower = pixels.min(axis=1)
    upper = pixels.max(axis=1)
    frame = np.array((record['width'], record['height']))
    return {
        'minimum_depth_m': minimum_depth,
        'minimum_margin_px': min(float(lower.min()), float((frame - upper).min())),
        'minimum_height_px': float((upper[:, 1] - lower[:, 1]).min()),
        'azimuth_deg': float(record['capture']['azimuth_deg']),
        'frame_size_px': frame.tolist(),
    }


def freeze(project, output):
    training = project / 'outputs/training'
    dataset = project / 'data/training/multiview_poses_v1'
    documents = {
        'dataset_manifest': dataset / 'manifest.json',
        'camera_table': dataset / 'cameras.json',
        'old_assessment': training / 'pose_mesh_contact_study/assessment_plan.json',
        'geometry_fusion': training / 'geometry_fusion_pilot/pilot_protocol.json',
        'camera_expansion': training / 'camera_expansion_study/camera_plan.json',
        'refinement': training / 'refinement_study/camera_plan.json',
    }
    manifest = load(documents['dataset_manifest'])
    records = {record['id']: record for record in load(documents['camera_table'])}
    old, fusion, expansion, refinement = (
        load(documents[name]) for name in ('old_assessment', 'geometry_fusion', 'camera_expansion', 'refinement'))
    poses = manifest['pose_splits']['test']
    if old['pose_ids'] != poses:
        raise ValueError('The original assessment no longer matches the canonical test poses')
    old_cameras = triple_cameras(old['triplets'])
    excluded = set(old_cameras)
    excluded.update(manifest['camera_splits']['train'])
    excluded.update(manifest['camera_splits']['validation'])
    excluded.update(fusion['pilot_fixed_triplet'])
    excluded.update(fusion['training_camera_ids'])
    excluded.update(triple_cameras(fusion['validation_triplets'] + fusion['known_pose_triplets']))
    excluded.update(expansion['base_camera_ids'])
    excluded.update(camera for stage in expansion['stages'] for camera in stage['camera_ids'])
    for plan in (expansion, refinement):
        for role in ('validation', 'assessment', 'regression'):
            excluded.update(plan.get(role, {}).get('camera_ids', []))

    meshes = []
    geometry_fingerprints = {}
    for pose in poses:
        geometry = project / manifest['pose_files'][pose]['geometry']
        with np.load(geometry, allow_pickle=False) as mesh:
            meshes.append(np.asarray(mesh['vertices'], dtype=np.float64))
        geometry_fingerprints[pose] = digest(geometry)
    mesh_vertices = np.stack(meshes)
    canonical_test = set(manifest['camera_splits']['test'])
    candidates = {}
    rejected_by_framing = []
    for camera in sorted(canonical_test - excluded):
        stats = frame_geometry(records[camera], mesh_vertices)
        if stats and stats['minimum_margin_px'] >= 2 and stats['minimum_height_px'] >= 70:
            candidates[camera] = stats
        else:
            rejected_by_framing.append(camera)

    def separation(group):
        angles = [candidates[camera]['azimuth_deg'] for camera in group]
        return min(abs((a - b + 180) % 360 - 180) for a, b in combinations(angles, 2))

    eligible_triples = [triple for triple in combinations(candidates, 3) if separation(triple) >= 25]
    pairs = [(a, b) for a, b in combinations(eligible_triples, 2) if set(a).isdisjoint(b)]
    if not pairs:
        raise ValueError('Two disjoint camera triples satisfying the preset framing and angle limits are required')
    pair = max(pairs, key=lambda groups: tuple(sorted(map(separation, groups))))
    triples = [list(triple) for triple in sorted(pair, key=separation, reverse=True)]
    selected = sorted(triple_cameras(triples))
    frames = {}
    for pose in poses:
        frames[pose] = {}
        for camera in selected:
            path = dataset / 'views' / pose / f'{camera}.png'
            with Image.open(path) as image:
                image.load()
                if image.mode != 'RGB' or list(image.size) != candidates[camera]['frame_size_px']:
                    raise ValueError(f'Stored frame and calibration differ for {pose}/{camera}')
            frames[pose][camera] = digest(path)

    result = {
        'format_version': 1,
        'pose_ids': poses,
        'triplets': triples,
        'dataset_manifest_sha256': digest(documents['dataset_manifest']),
        'cameras_sha256': digest(documents['camera_table']),
        'demo': {'pose_id': poses[0], 'camera_ids': triples[0]},
        'selection': 'Two disjoint canonical test camera triples maximizing the smaller minimum angular gap, using reference framing and camera metadata only.',
        'comparison_scope': 'Camera transfer on the same canonical held-out poses used in the preceding contact study. The cameras differ from the previous stage 4/5 assessment cameras and the listed train/development pools.',
        'minimum_margin_px': 2,
        'minimum_height_px': 70,
        'minimum_required_azimuth_gap_deg': 25,
        'minimum_azimuth_gaps_deg': [separation(triple) for triple in triples],
        'camera_candidate_count': len(candidates),
        'camera_geometry': candidates,
        'canonical_test_exclusions': sorted(canonical_test & excluded),
        'framing_rejected_camera_ids': rejected_by_framing,
        'reference_geometry_sha256': geometry_fingerprints,
        'source_sha256': {name: digest(path) for name, path in documents.items()},
        'frame_sha256': frames,
        'decoded_frame_count': len(poses) * len(selected),
        'input_case_count': len(poses) * len(triples),
    }
    with output.open('x', encoding='utf-8') as stream:
        stream.write(json.dumps(result, indent=2) + '\n')
    print(json.dumps({key: result[key] for key in ('triplets', 'minimum_azimuth_gaps_deg', 'camera_candidate_count', 'decoded_frame_count', 'input_case_count')}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    freeze(args.project, args.output)
