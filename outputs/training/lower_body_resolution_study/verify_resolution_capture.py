"""Verify each native/downsample pixel pair and matched camera/geometry seal."""

import argparse

from PIL import Image, ImageChops

from downsample_resolution_capture import APPEARANCES, HIGH, LOW, STUDY, camera_at_low, digest, read, write


def verify(phase):
    captures = STUDY / 'captures'
    prior = STUDY.with_name('lower_body_material_contact_study')
    reference = (STUDY if phase == 'test' else prior) / 'references'
    old_plan = prior / 'captures/standard/development_plan.json'
    inherited_ids = {item['id'] for item in read(old_plan)['camera_records']}
    roles = {'test'} if phase == 'test' else {'train', 'val'}
    case_rows = {r['id']: r for r in read(reference / 'examples.json')['examples'] if r['split'] in roles}
    count = 0
    reference_fields = ('chair_sha256', 'lights', 'camera_records', 'reference_mesh_sha256', 'case_families',
                        'examples_sha256', 'render_engine', 'samples', 'width', 'height')
    for appearance in APPEARANCES:
        native = captures / 'high' / appearance
        low = captures / 'low' / appearance
        middle = f'{phase}_plan.json'
        report_name = f'{phase}_report.json'
        native_plan, low_plan = read(native / middle), read(low / middle)
        native_report, low_report = read(native / report_name), read(low / report_name)
        if not (native_report['complete'] and low_report['complete'] and native_plan['native'] and not low_plan['native']):
            raise ValueError('Incomplete or incorrectly sized resolution streams')
        if (digest(native / middle) != native_report['capture_plan_sha256']
                or digest(low / middle) != low_report['capture_plan_sha256']
                or digest(native / report_name) != low_report['native_report_sha256']
                or digest(native / middle) != low_plan['native_plan_sha256']):
            raise ValueError('Capture provenance changed')
        current = tuple(native_plan[k] for k in reference_fields)
        if appearance == APPEARANCES[0]:
            baseline = current
        elif baseline != current:
            raise ValueError('Appearance groups differ in calibration, lighting or references')
        cameras = native_plan['camera_records']
        if (digest(reference / 'examples.json') != native_plan['examples_sha256']
                or set(native_plan['case_families']) != set(case_rows)
                or set(native_plan['reference_mesh_sha256']) != set(case_rows)):
            raise ValueError('Reference/phase manifest does not match capture')
        if (camera_at_low(cameras[0]) == cameras[0]
                or low_plan['camera_records'] != [camera_at_low(c) for c in cameras]):
            raise ValueError('Unexpected image calibration in low stream')
        ids = {c['id'] for c in cameras}
        role = 'holdout' if phase == 'test' else 'train'
        if len(ids) != len(cameras) or any(c['split'] != role for c in cameras):
            raise ValueError('Bad camera identities or roles')
        if (role == 'holdout' and (len(cameras) != 3 or ids & inherited_ids)
                or role == 'train' and (len(cameras) != 5 or ids - inherited_ids)):
            raise ValueError('Unexpected overlap with inherited cameras')
        expected = {f'cases/{case}/views/{camera["image"]}' for case in case_rows for camera in cameras}
        native_hashes, low_hashes = native_report['images_sha256'], low_report['images_sha256']
        if (expected != set(native_hashes) or expected != set(low_hashes)
                or len(expected) != native_report['image_count'] or len(expected) != low_report['image_count']):
            raise ValueError('Paired capture counts do not match')
        for case, row in case_rows.items():
            case_path = f'cases/{case}'
            mesh_path = reference / case_path / 'reference/mesh.npz'
            if digest(mesh_path) != native_plan['reference_mesh_sha256'][case] or row['family'] != native_plan['case_families'][case]:
                raise ValueError(f'Reference mesh/family changed in {case}')
            view_path = f'{case_path}/views/cameras.json'
            if read(native / view_path) != cameras or read(low / view_path) != low_plan['camera_records']:
                raise ValueError(f'A case camera changed in {case}')
        for key in sorted(expected):
            if digest(native / key) != native_hashes[key] or digest(low / key) != low_hashes[key]:
                raise ValueError(f'Image hash mismatch in {appearance}/{key}')
            with Image.open(native / key) as high_image, Image.open(low / key) as low_image:
                if high_image.mode != 'RGB' or low_image.mode != 'RGB' or high_image.size != HIGH or low_image.size != LOW:
                    raise ValueError(f'RGB dimensions changed in {appearance}/{key}')
                expected_image = high_image.resize(LOW, Image.Resampling.LANCZOS)
                if ImageChops.difference(expected_image, low_image).getbbox() is not None:
                    raise ValueError(f'Low image is not the exact Lanczos pair at {appearance}/{key}')
            count += 1
    summary = dict(phase=phase, cases=len(case_rows), views_per_case=len(ids), appearances=len(APPEARANCES),
                   rgb_pairs_verified=count, native_dimensions=list(HIGH), low_dimensions=list(LOW),
                   identical_scene_between_appearances=True, normalized_intrinsics_preserved=True)
    write(STUDY / f'capture_verification_{phase}.json', summary)
    print(summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('development', 'test', 'all'))
    args = parser.parse_args()
    for phase in ('development', 'test') if args.phase == 'all' else (args.phase,):
        verify(phase)


if __name__ == '__main__':
    main()
