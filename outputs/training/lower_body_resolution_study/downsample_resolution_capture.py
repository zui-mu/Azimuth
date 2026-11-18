"""Downsample strictly paired renders and verify their camera calibration and provenance."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

from PIL import Image


STUDY = Path(__file__).resolve().parent
HIGH = (768, 576)
LOW = (256, 192)
SCALE = 1. / 3.
APPEARANCES = ('standard', 'varied')


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temporary.replace(path)


def camera_at_low(record):
    if (record['width'], record['height']) != HIGH:
        raise ValueError('The native camera must describe a 768×576 image')
    # Pixel-edge camera coordinates are used throughout Azimuth. For exact 3:1
    # resize, both focal lengths and the principal point scale by one third.
    matrix = [[value / 3 for value in row] for row in record['K'][:2]] + [record['K'][2]]
    camera = {**record, 'width': LOW[0], 'height': LOW[1], 'K': matrix}
    for i in range(2):
        for j in range(3):
            if abs(camera['K'][i][j] / LOW[i] - record['K'][i][j] / HIGH[i]) > 1e-12:
                raise ValueError('Normalized camera intrinsics changed')
    return camera


def convert(phase, appearance):
    root = STUDY / ('runtime/smoke' if phase == 'smoke' else 'captures')
    high, low = root / 'high' / appearance, root / 'low' / appearance
    plan_path = high / f'{phase}_plan.json'
    report_path = high / f'{phase}_report.json'
    plan, report = read(plan_path), read(report_path)
    if not report['complete'] or report['capture_plan_sha256'] != digest(plan_path):
        raise ValueError('Native capture is incomplete or the plan changed')
    images = report['images_sha256']
    if len(images) != report['image_count'] or len(images) != len(plan['case_families']) * len(plan['camera_records']):
        raise ValueError('Native capture count mismatch')
    low_records = [camera_at_low(r) for r in plan['camera_records']]
    converted = {}
    for key in plan['case_families']:
        high_case, low_case = [p / 'cases' / key / 'views' for p in (high, low)]
        if read(high_case / 'cameras.json') != plan['camera_records']:
            raise ValueError(f'Stale native camera metadata for {key}')
        (low_case / 'images').mkdir(parents=True, exist_ok=True)
        write(low_case / 'cameras.json', low_records)
        for camera in low_records:
            before = high_case / camera['image']
            if digest(before) != images[before.relative_to(high).as_posix()]:
                raise ValueError(f'Native capture hash mismatch in {before}')
            after = low_case / camera['image']
            temporary = after.with_suffix('.tmp.png')
            with Image.open(before) as image:
                image.load()
                if image.mode != 'RGB' or image.size != HIGH:
                    raise ValueError(f'Invalid native RGB image in {before}')
                image.resize(LOW, Image.Resampling.LANCZOS).save(temporary, compress_level=4)
            with Image.open(temporary) as downsampled:
                downsampled.load()
                if downsampled.mode != 'RGB' or downsampled.size != LOW:
                    raise ValueError(f'Invalid low-resolution image in {temporary}')
            temporary.replace(after)
            converted[after.relative_to(low).as_posix()] = digest(after)

    low_plan_path = low / f'{phase}_plan.json'
    low_plan = {**plan, 'native': False, 'width': LOW[0], 'height': LOW[1], 'camera_records': low_records,
                'native_plan_sha256': digest(plan_path), 'resampler': 'Pillow LANCZOS', 'intrinsics_scale': SCALE}
    write(low_plan_path, low_plan)
    write(low / f'{phase}_report.json',
          dict(complete=True, image_count=len(converted), images_sha256=converted, width=LOW[0], height=LOW[1],
               capture_plan_sha256=digest(low_plan_path), native_report_sha256=digest(report_path)))
    print(f'{phase} {appearance}: verified and downsampled {len(converted)} matched RGB images', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('smoke', 'development', 'test'))
    args = parser.parse_args()
    for appearance in APPEARANCES:
        convert(args.phase, appearance)


if __name__ == '__main__':
    main()
