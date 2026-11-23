"""Metadata/geometry-only curriculum camera selection; no prediction artifacts."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from random import Random

import numpy as np

PROJECT = Path('E:/Coding/personal/Azimuth')
STAGE = Path(__file__).resolve().parent
DATASET = PROJECT / 'data/training/multiview_poses_v1'
load = lambda p: json.loads(p.read_text(encoding='utf-8'))
manifest = load(DATASET / 'manifest.json')
old_selection_path = PROJECT / 'outputs/training/image_learning_diagnostic/selection.json'
old = load(old_selection_path)
poses = old['pose_ids']
anchors = old['camera_ids']
records = {r['id']: r for r in load(DATASET / 'cameras.json')}
training = manifest['camera_splits']['train']
geometries = {}
source_hashes = {}
for pose in poses:
    path = PROJECT / manifest['pose_files'][pose]['geometry']
    with np.load(path) as geometry:
        geometries[pose] = np.asarray(geometry['vertices'], dtype=np.float64)
    source_hashes[path.relative_to(PROJECT).as_posix()] = sha256(path.read_bytes()).hexdigest()
rng = Random(2031)
previous_triplets = [rng.sample(training, 3) for _ in range(8)]
previous_cameras = set(c for group in previous_triplets for c in group)
quality = []
for name in training:
    record = records[name]
    capture = record['capture']
    r, t, k = (np.asarray(record[key], dtype=np.float64) for key in ('R', 't', 'K'))
    per_pose = []
    for pose, vertices in geometries.items():
        camera = vertices @ r.T + t
        image = camera @ k.T
        image = image[:, :2] / image[:, 2:]
        minimum, maximum = image.min(0), image.max(0)
        margin = float(min(minimum[0], minimum[1], record['width'] - maximum[0], record['height'] - maximum[1]))
        per_pose.append({'pose_id': pose, 'minimum_depth_m': float(camera[:,2].min()),
                         'margin_px': margin, 'bbox_height_px': float(maximum[1] - minimum[1]),
                         'bbox_width_px': float(maximum[0] - minimum[0])})
    row = {'camera_id': name, 'azimuth_deg': capture['azimuth_deg'] % 360,
           'elevation_deg': capture['elevation_deg'], 'distance_m': capture['distance_m'],
           'roll_deg': capture['roll_deg'], 'lens_mm': capture['lens_mm'], 'framing': capture['framing'],
           'min_margin_px': min(p['margin_px'] for p in per_pose),
           'min_body_height_px': min(p['bbox_height_px'] for p in per_pose),
           'min_depth_m': min(p['minimum_depth_m'] for p in per_pose), 'per_pose': per_pose}
    row['sector_30deg'] = int(row['azimuth_deg'] // 30)
    row['eligible'] = (row['min_margin_px'] >= 2 and row['min_body_height_px'] >= 80
                       and row['min_depth_m'] > 0 and abs(row['roll_deg']) <= 8
                       and -10 <= row['elevation_deg'] <= 55)
    quality.append(row)

eligible = [r for r in quality if r['eligible']]
report = {'pose_ids': poses, 'anchors': anchors, 'original_training_camera_count': len(training),
          'eligible_count': len(eligible), 'eligible_by_30deg_sector': dict(sorted(Counter(r['sector_30deg'] for r in eligible).items())),
          'fresh_eligible_count': sum(r['camera_id'] not in previous_cameras and r['camera_id'] not in anchors for r in eligible),
          'fresh_eligible_by_30deg_sector': dict(sorted(Counter(r['sector_30deg'] for r in eligible if r['camera_id'] not in previous_cameras and r['camera_id'] not in anchors).items())),
          'anchor_quality': [r for r in quality if r['camera_id'] in anchors],
          'previous_probe_triplets': previous_triplets,
          'selection_source_sha256': sha256(old_selection_path.read_bytes()).hexdigest(),
          'dataset_manifest_sha256': sha256((DATASET / 'manifest.json').read_bytes()).hexdigest(),
          'camera_table_file_sha256': sha256((DATASET / 'cameras.json').read_bytes()).hexdigest(),
          'geometry_source_hashes': source_hashes, 'all_camera_quality': quality,
          'method': 'Full neutral-SMPL-X mesh vertex projection in all six TRAIN poses; no network outputs read.'}
(STAGE / 'camera_feasibility.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
print(json.dumps({key: report[key] for key in ('eligible_count','eligible_by_30deg_sector','fresh_eligible_count','fresh_eligible_by_30deg_sector')}))
print('ANCHORS', json.dumps([{key:r[key] for key in ('camera_id','eligible','min_margin_px','min_body_height_px','elevation_deg','roll_deg')} for r in report['anchor_quality']]))
