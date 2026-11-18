"""Verify RGB image bytes, paired labels, and camera splits for direct-arm renders."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from PIL import Image


STUDY = Path(__file__).resolve().parent
PROJECT = STUDY.parents[2]
PHASES = {
    'pilot': ('train', 20, 6), 'train': ('train', 100, 6),
    'val': ('val', 20, 3), 'test': ('holdout', 40, 3),
}
APPEARANCES = ('plain', 'varied')
WIDTH, HEIGHT = 256, 192


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def extrinsics(camera):
    return tuple(np.r_[np.asarray(camera['R']).ravel(), camera['t']].round(7))


def check_calibration(camera):
    rotation = np.asarray(camera['R'])
    k = np.asarray(camera['K'])
    if (rotation.shape != (3, 3) or k.shape != (3, 3) or not np.isfinite(k).all()
            or not np.isfinite(camera['t']).all() or not np.allclose(rotation @ rotation.T, np.eye(3), atol=2e-6)
            or not np.isclose(np.linalg.det(rotation), 1., atol=2e-6)
            or (k.diagonal() <= 0).any() or camera['distortion'] != [0.] * 5
            or (camera['width'], camera['height']) != (WIDTH, HEIGHT)):
        raise ValueError(f'Invalid calibration for {camera["id"]}')


def verify(phase):
    role, poses, views = PHASES[phase]
    same = ('chair_sha256', 'reference_mesh_sha256', 'camera_records', 'case_families', 'actions',
            'examples_path', 'examples_sha256', 'width', 'height', 'samples', 'render_engine', 'sources_sha256')
    pairing, image_hashes, appearances = None, {}, {}
    for appearance in APPEARANCES:
        root = STUDY / 'captures' / appearance
        plan_file = root / f'{phase}_plan.json'
        plan, record = read(plan_file), read(root / f'{phase}_report.json')
        if (not record['complete'] or not record['chair_preserved'] or not record['matched_appearance_within_family']
                or digest(plan_file) != record['capture_plan_sha256'] or plan['appearance'] != appearance
                or (plan['width'], plan['height']) != (WIDTH, HEIGHT)):
            raise ValueError(f'Unsealed capture for {phase}/{appearance}')
        signature = [plan[key] for key in same]
        if pairing is None:
            pairing = signature
        elif pairing != signature:
            raise ValueError(f'Unpaired capture metadata for {phase}')
        for path, sha in plan['sources_sha256'].items():
            if digest(PROJECT / path) != sha:
                raise ValueError(f'Renderer source changed since capture: {path}')
        manifest = STUDY / plan['examples_path']
        if digest(manifest) != plan['examples_sha256']:
            raise ValueError(f'Reference manifest changed in {phase}')
        rows = {r['id']: r for r in read(manifest)['examples'] if r['split'] == ('train' if phase == 'pilot' else phase)}
        if (len(rows) != poses or {k: v['family'] for k, v in rows.items()} != plan['case_families']
                or {k: v['action'] for k, v in rows.items()} != plan['actions']):
            raise ValueError(f'Unexpected captured reference cases in {phase}')
        cameras = plan['camera_records']
        camera_keys = {extrinsics(c) for c in cameras}
        if (len(cameras) != views or len(camera_keys) != views or len({c['id'] for c in cameras}) != views
                or any(c['split'] != role for c in cameras)):
            raise ValueError(f'Invalid camera role or count for {phase}')
        for camera in cameras:
            check_calibration(camera)
        expected_image_paths = set()
        for name in rows:
            rel = Path('cases') / name
            digest_mesh = digest(STUDY / 'references' / rel / 'reference/mesh.npz')
            if (digest_mesh != plan['reference_mesh_sha256'][name]
                    or read(root / rel / 'views/cameras.json') != cameras):
                raise ValueError(f'Mesh or camera changed in {name}')
            expected_image_paths.update((rel / 'views' / camera['image']).as_posix() for camera in cameras)
        if set(record['images_sha256']) != expected_image_paths or record['image_count'] != poses * views:
            raise ValueError(f'Incomplete capture for {phase}/{appearance}')
        for image_path, sha in record['images_sha256'].items():
            path = root / image_path
            if digest(path) != sha:
                raise ValueError(f'Unmatched image hash for {path}')
            with Image.open(path) as image:
                image.load()
                if image.mode != 'RGB' or image.size != (WIDTH, HEIGHT):
                    raise ValueError(f'Invalid RGB image for {path}')
        image_hashes[appearance], appearances[appearance] = record['images_sha256'], plan['family_appearance']
    if any(a == image_hashes['varied'][name] for name, a in image_hashes['plain'].items()):
        raise ValueError(f'Plain and varied render identical in {phase}')
    if set(appearances['plain']) != set(appearances['varied']) or any(
            a == appearances['varied'][name] for name, a in appearances['plain'].items()):
        raise ValueError(f'Paired appearance intervention absent in {phase}')
    return dict(phase=phase, cases=poses, views=views, camera_role=role, images_verified=poses * views * len(APPEARANCES),
                calibration_shared_by_appearance=True, mesh_labels_verified=True), camera_keys, image_hashes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=(*PHASES, 'all'))
    args = parser.parse_args()
    phases = ('pilot', 'train', 'val', 'test') if args.phase == 'all' else (args.phase,)
    captures = {phase: verify(phase) for phase in phases}
    if args.phase == 'all':
        train, val, test = (captures[phase][1] for phase in ('train', 'val', 'test'))
        if train & val or train & test or val & test or captures['pilot'][1] != train:
            raise ValueError('Development and held-out camera roles overlap or pilot cameras changed')
        for appearance in APPEARANCES:
            if any(captures['train'][2][appearance].get(k) != v for k, v in captures['pilot'][2][appearance].items()):
                raise ValueError('Pilot frames changed in the completed training dataset')
    for phase, (metadata, _, _) in captures.items():
        path = STUDY / f'capture_verification_{phase}.json'
        path.write_text(json.dumps(metadata, indent=2) + '\n', encoding='utf-8')
        print(json.dumps(metadata), flush=True)
    if args.phase == 'all':
        print('Verified', sum(captures[p][0]['images_verified'] for p in ('train', 'val', 'test')),
              'unique images, reused pilot hashes, and disjoint calibrated camera rigs.', flush=True)


if __name__ == '__main__':
    main()
