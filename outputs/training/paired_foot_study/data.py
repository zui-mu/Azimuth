"""Validate paired references and extract the previous network's calibrated input."""
from collections import Counter
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
from PIL import Image, ImageDraw
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.with_name('foot_contact_study')))
import foot_model as feet
import train_feet as historical

STYLES = historical.STYLES
read, write, digest = feet.read, feet.write, historical.HASH
MODES = ('ground', 'small', 'medium', 'large')
SIZES = {'smoke': (1, 6), 'train': (32, 6), 'val': (12, 3), 'test': (24, 3)}


def case_dir(row, look):
    return HERE / 'captures' / look / 'cases' / row['id'] / 'views'


def reference(row):
    return HERE / 'references/cases' / row['id'] / 'reference'


def validate(split):
    path = HERE / 'references' / f'{split}.json'
    rows = read(path)['examples']
    report = read(HERE / 'captures' / f'{split}.json')
    families, views = SIZES[split]
    assert digest(path) == report['manifest'] and report['projection_max_px'] < .01
    assert len(rows) == families * 7 and len({r['id'] for r in rows}) == len(rows)
    assert Counter(Counter(r['family'] for r in rows).values()) == {7: families}
    assets = {key: feet.geometry(HERE / 'furniture' / key) for key in report['rigs']}
    found = set()
    for row in rows:
        for name, value in row['reference_sha256'].items():
            assert digest(reference(row) / name) == value, row['id']
        geometry = read(reference(row) / 'quality.json')['geometry']
        assert feet.previous.clear(geometry)
        assert -.1 <= feet.previous.seat_gap(geometry) <= 5.
        height = feet.previous.foot_heights(geometry)
        assert np.allclose(height.tolist(), list(row['height_mm'].values()), atol=1e-4)
        for look in STYLES:
            folder = case_dir(row, look)
            records = read(folder / 'cameras.json')
            assert records == report['rigs'][row['furniture']] and len(records) == views
            assert read(folder / 'registration.json')['furniture'] == row['furniture']
            for camera in records:
                image = folder / camera['image']
                rel = image.relative_to(HERE).as_posix()
                assert digest(image) == report['images'][rel]
                with Image.open(image) as pixels:
                    assert pixels.size == (512, 384)
                    pixels.verify()
                found.add(rel)
    assert found == report['images'].keys()
    return rows, assets, report


def loaded_inputs(runtime, body, normal, row, look, asset, triples):
    folder = case_dir(row, look)
    placement = read(folder / 'registration.json')
    records = feet.local_cameras(read(folder / 'cameras.json'), placement['world_from_furniture'])
    evidence = runtime.tokens(folder, records, asset)
    for triple in triples:
        viewed = [records[i] for i in triple]
        item = feet.inputs(runtime, body, normal, folder, viewed, asset, evidence[list(triple)])
        item.update(target=torch.tensor([row['height_mm'][side] for side in ('left', 'right')]),
                    record=row, appearance=look, asset=asset, folder=folder, records=viewed)
        yield item


def tensors(items):
    return SimpleNamespace(items=items, **{name: torch.stack([x[name] for x in items])
                                           for name in ('low', 'camera', 'prior', 'target')})


@torch.no_grad()
def capture(split, runtime, body, normal):
    rows, assets, _ = validate(split)
    triples = historical.TRAIN_TRIPLES if split in ('train', 'smoke') else ((0, 1, 2),)
    return tensors([sample for row in rows for look in STYLES
                    for sample in loaded_inputs(runtime, body, normal, row, look, assets[row['furniture']], triples)])


def verify_crops(items, runtime, picture_path=None):
    minimum_fraction, minimum_margin = 1., float('inf')
    centered_count, views = 0, 0
    projected_gap = []
    atlas = Image.new('RGB', (6 * 100 + 145, 7 * 99), (246, 247, 248)) if picture_path else None
    draw = ImageDraw.Draw(atlas) if atlas else None
    for index, sample in enumerate(items):
        asset, row = sample['asset'], sample['record']
        mesh = runtime.constraints(asset)
        _, joints = mesh.surface(sample['q'], sample['t'])
        with np.load(reference(row) / 'mesh.npz') as source:
            vertices = source['vertices']
        for view, camera in enumerate(sample['records']):
            for side_id, side in enumerate(('left', 'right')):
                center = joints[list(feet.BODY_JOINTS[side_id])].numpy().mean(0)
                box = feet.bounds(center, camera, asset['floor_z'])
                indices = torch.cat([getattr(mesh, f'{side}_{part}') for part in ('heel', 'forefoot')])
                ids = mesh.vertex_indices[indices].numpy()
                points = vertices[ids] @ np.asarray(camera['R']).T + np.asarray(camera['t'])
                uvw = points @ np.asarray(camera['K']).T
                uv = uvw[:, :2] / uvw[:, 2:]
                if row['lifted_side'] == side:
                    lowest = vertices[ids][vertices[ids, 2].argmin()].copy()
                    sole = lowest.copy()
                    lowest[2] = asset['floor_z']
                    pair = np.stack((sole, lowest)) @ np.asarray(camera['R']).T + np.asarray(camera['t'])
                    frame = pair @ np.asarray(camera['K']).T
                    endpoints = frame[:, :2] / frame[:, 2:]
                    projected_gap.append(float(np.linalg.norm(endpoints[0] - endpoints[1]) / 2))
                margins = np.minimum(uv - box[:2], box[2:] - uv).min(1)
                minimum_fraction = min(minimum_fraction, float((margins >= 0).mean()))
                minimum_margin = min(minimum_margin, float(margins.min()))
                centered_count += int(margins.min() >= 0)
                views += 1
                if atlas:
                    x, y = 145 + (view * 2 + side_id) * 100, index * 99
                    patch = Image.fromarray(sample['low'][view, side_id].permute(1, 2, 0).numpy())
                    atlas.paste(patch.resize((92, 92)), (x, y))
                    draw.text((x + 2, y + 3), f'{view+1} {side[0].upper()}', fill=(255, 255, 255),
                              stroke_width=1, stroke_fill=(30, 30, 30))
        if atlas:
            draw.text((7, index * 99 + 12), row['action'], fill=(24, 30, 37))
            draw.text((7, index * 99 + 33), ' / '.join(f'{x:.1f}' for x in row['height_mm'].values()) + ' mm',
                      fill=(24, 30, 37))
    if atlas:
        atlas.save(picture_path)
    return dict(crops=views, fully_covered=centered_count, min_sole_fraction=minimum_fraction,
                min_source_pixel_margin=minimum_margin, projected_gap_px_at_256=projected_gap)


if __name__ == '__main__':
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    runtime = feet.previous.Runtime()
    model, normals = feet.previous.load_model('conditioned')
    examples = capture('smoke', runtime, model, normals)
    assert len(examples.items) == 28
    numbers = verify_crops(examples.items, runtime)
    assert numbers['fully_covered'] == numbers['crops'], numbers
    verify_crops(examples.items[::4], runtime, HERE / 'pilot_crops.png')
    write(HERE / 'pilot_check.json', numbers)
    print(numbers, flush=True)
