"""Select the local geometry pilot's cameras from reference geometry and calibration."""

from collections import Counter
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path

import numpy as np


PROJECT = Path('E:/Coding/personal/Azimuth')
DATASET = PROJECT / 'data/training/multiview_poses_v1'
OLD_PLAN = PROJECT / 'outputs/training/camera_expansion_study/camera_plan.json'
OUTPUT = Path(__file__).with_name('pilot_protocol.json')
MIN_GAP = 25.0


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def fingerprint(path):
    return sha256(path.read_bytes()).hexdigest()


def framing(record, vertices):
    rotation = np.asarray(record['R'])
    translation = np.asarray(record['t'])
    intrinsic = np.asarray(record['K'])
    points = vertices @ rotation.T + translation
    depth = points[..., 2]
    if np.min(depth) <= 0.0:
        return {'minimum_depth_m': float(np.min(depth)), 'margin_px': None, 'body_height_px': None}
    pixels = (points @ intrinsic.T)[..., :2] / depth[..., None]
    minimum = pixels.min(axis=1)
    maximum = pixels.max(axis=1)
    margins = np.minimum(minimum, np.asarray([record['width'], record['height']]) - maximum)
    return {
        'minimum_depth_m': float(np.min(depth)),
        'margin_px': float(np.min(margins)),
        'body_height_px': float(np.min(maximum[:, 1] - minimum[:, 1])),
    }


def eligible(record, quality):
    capture = record['capture']
    return (
        quality['minimum_depth_m'] > 0
        and quality['margin_px'] >= 2
        and quality['body_height_px'] >= 80
        and abs(capture['roll_deg']) <= 8
        and -10 <= capture['elevation_deg'] <= 55
    )


def angle_gap(a, b):
    return abs((a - b + 180) % 360 - 180)


def training_pool(records, quality, azimuths, anchors):
    selected = [camera for camera in anchors if camera in records]
    for sector in range(12):
        candidates = [c for c in records if sector == int(azimuths[c] // 30)]
        if len(candidates) < 4:
            raise RuntimeError(f'Only {len(candidates)} eligible cameras in training sector {sector}')
        for offset in (3.75, 11.25, 18.75, 26.25):
            if sum(int(azimuths[c] // 30) == sector for c in selected) == 4:
                break
            angle = sector * 30 + offset
            choice = min(
                (c for c in candidates if c not in selected),
                key=lambda camera: (
                    angle_gap(azimuths[camera], angle),
                    -quality[camera]['margin_px'], camera,
                ),
            )
            selected.append(choice)
    return selected


def validation_triplets(available, azimuths):
    """Allocate distinct cameras near four staggered sets of azimuth targets."""
    triples = []
    remaining = set(available)
    for start in (0, 30, 60, 90):
        targets = [start + offset for offset in (0, 120, 240)]
        valid = []
        for triple in combinations(sorted(remaining), 3):
            gaps = [angle_gap(azimuths[a], azimuths[b]) for a, b in combinations(triple, 2)]
            if min(gaps) < MIN_GAP:
                continue
            observed = sorted(azimuths[c] for c in triple)
            score = sum(angle_gap(angle, target) ** 2 for angle, target in zip(observed, targets))
            valid.append((score, -min(gaps), triple))
        if not valid:
            raise RuntimeError('Cannot allocate four disjoint adequately separated validation triples')
        triple = min(valid)[2]
        triples.append(list(triple))
        remaining.difference_update(triple)
    return triples


def old_probe_triplets(old, train_ids):
    selected = []
    used = set()
    for triple in old['assessment']['triplets']:
        ids = set(triple)
        if not ids & (used | set(train_ids)):
            selected.append(triple)
            used.update(triple)
        if len(selected) == 4:
            break
    return selected


def main():
    manifest_path = DATASET / 'manifest.json'
    cameras_path = DATASET / 'cameras.json'
    manifest = read(manifest_path)
    old = read(OLD_PLAN)
    records = {record['id']: record for record in read(cameras_path)}
    azimuths = {name: row['capture']['azimuth_deg'] % 360 for name, row in records.items()}
    train_poses = manifest['pose_splits']['train']
    val_poses = manifest['pose_splits']['validation']
    pilot_poses = old['pose_ids']
    anchors = old['base_camera_ids']
    assert set(pilot_poses) <= set(train_poses) and not set(train_poses) & set(val_poses)
    assert set(anchors) <= set(manifest['camera_splits']['train'])
    assert manifest['complete'] and len(train_poses) == 24 and len(val_poses) == 6
    geometry_hashes = {}
    meshes = []
    for pose in train_poses + val_poses:
        path = PROJECT / manifest['pose_files'][pose]['geometry']
        geometry_hashes[path.relative_to(PROJECT).as_posix()] = fingerprint(path)
        with np.load(path, allow_pickle=False) as mesh:
            meshes.append(mesh['vertices'].astype(np.float64))
    vertices = np.stack(meshes)

    train_candidates = old['stages'][-1]['camera_ids']
    val_candidates = manifest['camera_splits']['validation']
    quality = {camera: framing(records[camera], vertices) for camera in train_candidates + val_candidates}
    train_valid = [c for c in train_candidates if eligible(records[c], quality[c])]
    val_valid = [c for c in val_candidates if eligible(records[c], quality[c])]
    train_ids = training_pool(train_valid, quality, azimuths, anchors)
    val_triples = validation_triplets(val_valid, azimuths)
    probe_triples = old_probe_triplets(old, train_ids)
    assert len(probe_triples) == 4 and len(train_ids) == len(set(train_ids)) == 48
    validation_ids = {c for triple in val_triples for c in triple}
    probe_ids = {c for triple in probe_triples for c in triple}
    assert len(validation_ids) == 12 and not validation_ids & set(train_ids + anchors)
    assert not probe_ids & (validation_ids | set(train_ids + anchors))
    assert all(
        angle_gap(azimuths[a], azimuths[b]) >= MIN_GAP
        for triple in [anchors] + val_triples + probe_triples
        for a, b in combinations(triple, 2)
    )
    pairs = (
        {(pose, cam) for pose in pilot_poses for cam in set(anchors) | probe_ids}
        | {(pose, cam) for pose in train_poses for cam in train_ids}
        | {(pose, cam) for pose in val_poses for cam in validation_ids}
    )
    for pose, camera in pairs:
        image = DATASET / 'views' / pose / f'{camera}.png'
        if not image.is_file() or not image.stat().st_size:
            raise FileNotFoundError(image)

    plan = {
        'format_version': 1,
        'pilot_pose_ids': pilot_poses,
        'pilot_fixed_triplet': anchors,
        'train_pose_ids': train_poses,
        'validation_pose_ids': val_poses,
        'training_camera_ids': train_ids,
        'validation_triplets': val_triples,
        'known_pose_triplets': probe_triples,
        'minimum_pair_azimuth_gap_deg': MIN_GAP,
        'dataset_manifest_sha256': fingerprint(manifest_path),
        'cameras_sha256': fingerprint(cameras_path),
        'source_camera_plan_sha256': fingerprint(OLD_PLAN),
        'geometry_sha256': geometry_hashes,
        'camera_azimuth_deg': {c: azimuths[c] for c in sorted(set(train_ids + anchors) | validation_ids | probe_ids)},
        'framing_across_train_and_validation_poses': {c: quality[c] for c in train_ids + sorted(validation_ids)},
        'camera_counts_by_30deg_sector': {
            name: dict(sorted(Counter(int(azimuths[c] // 30) for c in cameras).items()))
            for name, cameras in [('training', train_ids), ('validation', validation_ids)]
        },
        'framing_policy': {'pose_count': len(vertices), 'margin_px': 2, 'body_height_px': 80, 'max_abs_roll_deg': 8,
                           'elevation_deg': [-10, 55]},
        'images_checked_for_presence': len(pairs),
        'demo': {'pose_id': val_poses[0], 'camera_ids': val_triples[0]},
        'method': 'Copy six fixed poses and anchor cameras. Project each of 30 reference meshes into the previous 144 '
                  'training candidates and the 36 canonical validation candidates without predictions. Allocate four '
                  'fully framed training cameras per 30-degree azimuth sector. Allocate four disjoint validation '
                  'triples near staggered 0/120/240-degree azimuths. Retain four disjoint historical assessment '
                  'triples for a secondary known-pose probe. Freeze one validation demo before training.',
        'limits': 'Validation uses existing canonical development poses and cameras. Test pose labels and predictions '
                  'are outside this protocol. Full frame membership does not establish anatomical visibility.',
    }
    OUTPUT.write_text(json.dumps(plan, indent=2) + '\n', encoding='utf-8')
    print(f'{OUTPUT}: {len(train_ids)} training cameras, {len(val_triples)} validation triples, '
          f'{len(probe_triples)} known-pose probe triples, {len(pairs)} images present')


if __name__ == '__main__':
    main()
