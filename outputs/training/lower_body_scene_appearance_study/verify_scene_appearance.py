"""Independently verify RGB bytes, camera roles, and the paired scene interventions."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


STUDY = Path(__file__).resolve().parent
PHASES = {'train': ('train', 32, 5), 'val': ('val', 16, 5), 'test': ('holdout', 32, 3)}
APPEARANCES = ('plain', 'varied')
ACTIONS = ('ground', 'left', 'right', 'reach')
WIDTH, HEIGHT = 256, 192


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def camera_key(camera):
    return tuple(np.r_[np.asarray(camera['R']).ravel(), camera['t']].round(6))


def check_calibration(camera):
    rotation = np.asarray(camera['R'])
    intrinsics = np.asarray(camera['K'])
    if (not np.allclose(rotation @ rotation.T, np.eye(3), atol=2e-6)
            or not np.isclose(np.linalg.det(rotation), 1, atol=2e-6)
            or (camera['width'], camera['height']) != (WIDTH, HEIGHT)
            or not np.isfinite(camera['t']).all() or (intrinsics.diagonal() <= 0).any()
            or camera['distortion'] != [0.] * 5):
        raise ValueError(f'Invalid calibration for {camera["id"]}')


def verify(phase):
    role, poses, views = PHASES[phase]
    reference = STUDY / 'references'
    manifest = reference / ('examples_train.json' if phase == 'train' else 'examples.json')
    rows = {r['id']: r for r in read(manifest)['examples'] if r['split'] == phase}
    roster = {name: row['family'] for name, row in rows.items()}
    actions = {name: row['action'] for name, row in rows.items()}
    if len(rows) != poses:
        raise ValueError(f'Wrong number of references in {phase}')
    matched_keys = ('chair_sha256', 'reference_mesh_sha256', 'camera_records', 'case_families',
                    'actions', 'examples_sha256', 'width', 'height', 'samples', 'render_engine', 'renderer_sha256')
    baseline = None
    image_hashes, styles = {}, {}
    for appearance in APPEARANCES:
        output = STUDY / 'captures' / appearance
        plan_path = output / f'{phase}_plan.json'
        plan, report = read(plan_path), read(output / f'{phase}_report.json')
        if (not report['complete'] or report['capture_plan_sha256'] != digest(plan_path)
                or not report['chair_preserved'] or not report['matched_appearance_within_family']
                or plan['appearance'] != appearance or plan['renderer_sha256'] != digest(STUDY / 'render_scene_appearance.py')):
            raise ValueError(f'Capture provenance changed in {phase}/{appearance}')
        current = tuple(plan[key] for key in matched_keys)
        if baseline is None:
            baseline = current
        elif current != baseline:
            raise ValueError(f'Capture geometry or calibration differs by appearance in {phase}')
        cameras = plan['camera_records']
        if (len(cameras) != views or len({r['id'] for r in cameras}) != views
                or len({camera_key(r) for r in cameras}) != views or any(r['split'] != role for r in cameras)):
            raise ValueError(f'Wrong camera count, role or repeats in {phase}')
        for camera in cameras:
            check_calibration(camera)
        if plan['examples_sha256'] != digest(manifest) or plan['case_families'] != roster or plan['actions'] != actions:
            raise ValueError(f'Capture reference roster changed in {phase}')
        expected = set()
        for name in rows:
            where = Path('cases') / name
            if (digest(reference / where / 'reference/mesh.npz') != plan['reference_mesh_sha256'][name]
                    or read(output / where / 'views/cameras.json') != cameras):
                raise ValueError(f'Reference or camera changed for {name}')
            expected.update((where / 'views' / camera['image']).as_posix() for camera in cameras)
        if expected != set(report['images_sha256']) or report['image_count'] != poses * views:
            raise ValueError(f'Incomplete capture in {phase}/{appearance}')
        for path, expected_hash in report['images_sha256'].items():
            file = output / path
            if digest(file) != expected_hash:
                raise ValueError(f'Image hash changed for {file}')
            with Image.open(file) as image:
                image.load()
                if image.mode != 'RGB' or image.size != (WIDTH, HEIGHT):
                    raise ValueError(f'Image is not the expected RGB capture for {file}')
        image_hashes[appearance] = report['images_sha256']
        styles[appearance] = plan['family_appearance']
    if any(image_hashes['plain'][p] == image_hashes['varied'][p] for p in expected):
        raise ValueError('An appearance pair produced identical pixels')
    if (any(v['background'] for v in styles['plain'].values())
            or any(not v['background'] or min(v['slot_faces'][1:]) < 1 for v in styles['varied'].values())
            or any(styles['plain'][k]['lights'] == v['lights'] for k, v in styles['varied'].items())):
        raise ValueError('Missing planned variation in a family')
    current_keys = {camera_key(camera) for camera in cameras}
    for other in PHASES.keys() - {phase}:
        plan_path = STUDY / 'captures/plain' / f'{other}_plan.json'
        if plan_path.exists() and current_keys & {camera_key(r) for r in read(plan_path)['camera_records']}:
            raise ValueError(f'Camera leaked between {phase} and {other}')
    summary = dict(phase=phase, cases=poses, views=views, role=role, images_verified=poses * views * len(APPEARANCES),
                   appearance_pairs_verified=poses * views, matched_calibration_and_geometry=True,
                   appearance_changes_each_family=True, camera_poses_disjoint_between_present_phases=True)
    result = STUDY / f'capture_verification_{phase}.json'
    pending = result.with_suffix('.tmp.json')
    pending.write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
    pending.replace(result)
    print(summary, flush=True)


def contact_sheet():
    """Review a development family and the exact matched view in both appearances."""
    rows = read(STUDY / 'references/examples_train.json')['examples']
    family = min(row['family'] for row in rows)
    actions = {row['action']: row['id'] for row in rows if row['family'] == family}
    background, text = '#181c23', '#eeeeee'
    gap, pad, title, bar = 12, 18, 34, 25
    width = pad * 2 + WIDTH * 4 + gap * 3
    height = title + pad + (HEIGHT + bar) * 2 + gap
    sheet = Image.new('RGB', (width, height), background)
    draw = ImageDraw.Draw(sheet)
    draw.text((pad, pad // 2), 'AZIMUTH  /  Paired scene appearance review', fill=text)
    filenames = ('Grounded', 'Left lift', 'Right lift', 'Reach')
    for row, appearance in enumerate(APPEARANCES):
        y = title + row * (HEIGHT + bar + gap)
        for col, (name, action) in enumerate(zip(filenames, ACTIONS, strict=True)):
            x = pad + col * (WIDTH + gap)
            path = STUDY / 'captures' / appearance / 'cases' / actions[action] / 'views'
            selected = read(path / 'cameras.json')[1]
            with Image.open(path / selected['image']) as image:
                sheet.paste(image, (x, y + bar))
            draw.text((x, y + 5), f'{appearance.title()}  /  {name}', fill=text)
    output = STUDY / 'scene_pair_preview.png'
    sheet.save(output)
    print(output, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('all', *PHASES))
    parser.add_argument('--preview', action='store_true')
    args = parser.parse_args()
    for phase in PHASES if args.phase == 'all' else (args.phase,):
        verify(phase)
    if args.preview:
        contact_sheet()


if __name__ == '__main__':
    main()
