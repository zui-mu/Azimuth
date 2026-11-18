"""Verify matched RGB captures, pose provenance and role-separated camera transforms."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image


STUDY = Path(__file__).resolve().parent
MATERIAL = STUDY.with_name('lower_body_material_contact_study')
RESOLUTION = STUDY.with_name('lower_body_resolution_study')
PHASES = {'train': ('train', 24, 9), 'val': ('val', 12, 5), 'test': ('holdout', 24, 3)}
APPEARANCES = ('standard', 'varied')


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def camera_key(record):
    return tuple(np.r_[np.asarray(record['R']).ravel(), record['t']].round(6))


def verify(phase):
    role, poses, views = PHASES[phase]
    reference = (MATERIAL if phase == 'train' else STUDY) / 'references'
    examples = reference / 'examples.json'
    rows = {row['id']: row for row in read(examples)['examples'] if row['split'] == phase}
    if len(rows) != poses:
        raise ValueError(f'Unexpected phase size {phase}')
    baseline = None
    matched_keys = ('camera_records', 'chair_sha256', 'lights', 'reference_mesh_sha256', 'case_families',
                    'examples_sha256', 'width', 'height', 'render_engine', 'samples')
    for appearance in APPEARANCES:
        out = STUDY / 'captures' / appearance
        plan_path = out / f'{phase}_plan.json'
        plan, report = read(plan_path), read(out / f'{phase}_report.json')
        if (not report['complete'] or report['capture_plan_sha256'] != digest(plan_path)
                or not report['chair_preserved'] or not report['lights_preserved'] or plan['appearance'] != appearance):
            raise ValueError(f'Capture provenance changed in {phase}/{appearance}')
        current = tuple(plan[key] for key in matched_keys)
        if baseline is None:
            baseline = current
        elif current != baseline:
            raise ValueError(f'Capture geometry, lighting or calibration mismatch between appearances in {phase}')
        cameras = plan['camera_records']
        if (len(cameras) != views or len({r['id'] for r in cameras}) != views
                or len({camera_key(r) for r in cameras}) != views or any(r['split'] != role for r in cameras)):
            raise ValueError(f'Wrong camera count, role, or repeats in {phase}')
        if phase == 'train':
            previous = read(RESOLUTION / 'captures/low/standard/development_plan.json')['camera_records']
            inherited = {camera_key(r) for r in previous}
            if len(inherited) != 5 or len(inherited & {camera_key(r) for r in cameras}) != 5:
                raise ValueError('Expected five exact prior training cameras in the new train split')
        for record in cameras:
            rotation = np.asarray(record['R'])
            intrinsics = np.asarray(record['K'])
            if (not np.allclose(rotation @ rotation.T, np.eye(3), atol=2e-6)
                    or not np.isclose(np.linalg.det(rotation), 1, atol=2e-6)
                    or (record['width'], record['height']) != (256, 192)
                    or not np.isfinite(record['t']).all() or (intrinsics.diagonal() <= 0).any()
                    or record['distortion'] != [0.] * 5):
                raise ValueError(f"Invalid calibration at {record['id']}")
        if (plan['examples_sha256'] != digest(examples) or set(plan['case_families']) != set(rows)
                or set(plan['reference_mesh_sha256']) != set(rows)):
            raise ValueError(f'Capture pose roster changed in {phase}/{appearance}')
        expected = set()
        for pose_id, row in rows.items():
            where = Path('cases') / pose_id
            if (digest(reference / where / 'reference/mesh.npz') != plan['reference_mesh_sha256'][pose_id]
                    or plan['case_families'][pose_id] != row['family']
                    or read(out / where / 'views/cameras.json') != cameras):
                raise ValueError(f'Capture reference or camera changed in {pose_id}')
            expected.update((where / 'views' / record['image']).as_posix() for record in cameras)
        if expected != set(report['images_sha256']) or report['image_count'] != poses * views:
            raise ValueError(f'Incomplete captures in {phase}/{appearance}')
        for image_path, expected_hash in report['images_sha256'].items():
            if digest(out / image_path) != expected_hash:
                raise ValueError(f'Image hash changed in {appearance}/{image_path}')
            with Image.open(out / image_path) as image:
                image.load()
                if image.mode != 'RGB' or image.size != (256, 192):
                    raise ValueError(f'Image dimensions or RGB channels changed in {appearance}/{image_path}')
    current_keys = {camera_key(camera) for camera in cameras}
    for other in PHASES.keys() - {phase}:
        plan_path = STUDY / 'captures/standard' / f'{other}_plan.json'
        if plan_path.exists() and current_keys & {camera_key(r) for r in read(plan_path)['camera_records']}:
            raise ValueError(f'Camera leak between {phase} and {other}')
    summary = dict(phase=phase, cases=poses, views=views, role=role, images_verified=poses * views * len(APPEARANCES),
                   same_calibration_and_geometry_for_both_appearances=True,
                   camera_poses_disjoint_from_other_present_phases=True)
    result = STUDY / f'capture_verification_{phase}.json'
    partial = result.with_suffix('.tmp.json')
    partial.write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
    partial.replace(result)
    print(summary, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('all', *PHASES))
    args = parser.parse_args()
    for phase in PHASES if args.phase == 'all' else (args.phase,):
        verify(phase)


if __name__ == '__main__':
    sys.exit(main())
