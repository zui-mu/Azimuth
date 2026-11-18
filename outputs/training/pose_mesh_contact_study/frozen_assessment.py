"""Choose assessment cameras based on reference framing before optimization."""
import argparse
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path

import numpy as np


def freeze(project, output):
    dataset = project / 'data/training/multiview_poses_v1'
    manifest_file = dataset / 'manifest.json'
    camera_file = dataset / 'cameras.json'
    manifest = json.loads(manifest_file.read_text(encoding='utf-8'))
    records = {row['id']: row for row in json.loads(camera_file.read_text(encoding='utf-8'))}
    poses = manifest['pose_splits']['test']
    meshes = []
    for pose in poses:
        geometry = project / manifest['pose_files'][pose]['geometry']
        with np.load(geometry, allow_pickle=False) as mesh:
            meshes.append(np.asarray(mesh['vertices'], dtype=float))
    points = np.stack(meshes)
    eligible = []
    azimuth = {}
    for camera in manifest['camera_splits']['test']:
        row = records[camera]
        xyz = points @ np.asarray(row['R']).T + np.asarray(row['t'])
        if xyz[..., 2].min() <= 0:
            continue
        homogeneous = xyz @ np.asarray(row['K']).T
        uv = homogeneous[..., :2] / homogeneous[..., 2:]
        lower, upper = uv.min(axis=1), uv.max(axis=1)
        screen = np.array([row['width'], row['height']])
        margin = min(float(lower.min()), float((screen - upper).min()))
        person_height = float((upper[:, 1] - lower[:, 1]).min())
        if margin >= 2. and person_height >= 70.:
            azimuth[camera] = float(row['capture']['azimuth_deg'])
            eligible.append(camera)

    def separation(group):
        return min(abs((azimuth[a] - azimuth[b] + 180) % 360 - 180) for a, b in combinations(group, 2))

    triples = []
    candidates = sorted(eligible)
    while len(candidates) >= 3 and len(triples) < 4:
        group = max(combinations(candidates, 3), key=separation)
        if separation(group) < 25:
            break
        triples.append(list(group))
        candidates = [item for item in candidates if item not in group]
    if len(triples) != 4:
        raise ValueError(f'Only {len(triples)} independent camera triples were available')
    plan = {'pose_ids': poses, 'triplets': triples, 'selection': 'four disjoint maximally separated triples among fully framed canonical test cameras',
            'camera_candidate_count': len(eligible), 'minimum_margin_px': 2, 'minimum_height_px': 70,
            'minimum_azimuth_gaps_deg': [separation(group) for group in triples],
            'dataset_manifest_sha256': sha256(manifest_file.read_bytes()).hexdigest(),
            'cameras_sha256': sha256(camera_file.read_bytes()).hexdigest(),
            'demo': {'pose_id': poses[0], 'camera_ids': triples[0]}}
    with output.open('x', encoding='utf-8') as stream:
        stream.write(json.dumps(plan, indent=2) + '\n')
    print(plan)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    arguments = parser.parse_args()
    freeze(arguments.project, arguments.output)
