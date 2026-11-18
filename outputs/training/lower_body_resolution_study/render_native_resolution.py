"""Render genuinely high-resolution, paired observations in calibrated chair coordinates."""

import argparse
from math import cos, radians, sin
from pathlib import Path
import sys
from time import perf_counter

import bpy
import numpy as np


STUDY = Path(__file__).resolve().parent
ROOT = STUDY.parents[2]
MATERIAL = STUDY.with_name('lower_body_material_contact_study')
sys.dont_write_bytecode = True
sys.path.insert(0, str(MATERIAL))

import render_material_contact as previous
import render_views


WIDTH, HEIGHT = 768, 576
APPEARANCES = ('standard', 'varied')
SEED = 20261119
TEST_BODY = ((.34, .26, .17, .44), (.24, .40, .50, .62), (.51, .36, .28, .75), (.41, .47, .33, .36))
TEST_FLOOR = ((.47, .46, .40, .68), (.31, .38, .41, .81), (.27, .23, .21, .53), (.39, .52, .47, .48))


def camera_specs(phase):
    if phase != 'test':
        path = MATERIAL / 'captures/standard/development_plan.json'
        records = previous.read_json(path)['camera_records']
        selected = [record['capture'] for record in records if record['id'] != 'train_near_right']
        if len(selected) != 5:
            raise ValueError('Expected five unchanged development camera poses')
        return selected[:1] if phase == 'smoke' else selected

    target = [.006, .164, .240]
    settings = (('resolution_holdout_left', -55, 9, 2.44, 33, -.90),
                ('resolution_holdout_front', 3, 16, 2.50, 34, .65),
                ('resolution_holdout_right', 63, 4, 2.48, 33.5, 1.1))
    specs = []
    for name, yaw, pitch, radius, focal, roll in settings:
        angle, elevation = radians(yaw), radians(pitch)
        offset = [radius * cos(elevation) * sin(angle), radius * cos(elevation) * cos(angle), radius * sin(elevation)]
        specs.append(dict(id=name, split='holdout', target=target, location=[a + b for a, b in zip(target, offset)],
                          azimuth_deg=yaw, elevation_deg=pitch, distance_m=radius, lens_mm=focal, roll_deg=roll,
                          framing='whole'))
    return specs


def palettes(rows, phase):
    if phase != 'test':
        capture = MATERIAL / 'captures/both/development_plan.json'
        return previous.read_json(capture)['material_palette']
    families = sorted({r['family'] for r in rows})
    assignments = {}
    for kind, values, seed in (('body', TEST_BODY, SEED), ('floor', TEST_FLOOR, SEED + 1)):
        pool = list(values) * ((len(families) + len(values) - 1) // len(values))
        order = np.random.default_rng(seed).permutation(len(pool))
        assignments[kind] = [pool[i] for i in order[:len(families)]]
    return {family: {key: list(pool[i]) for key, pool in assignments.items()} for i, family in enumerate(families)}


def capture_scene(reference, rows, phase):
    render_views.WIDTH, render_views.HEIGHT = WIDTH, HEIGHT
    source = ROOT / 'model/chair.blend'
    bpy.ops.wm.open_mainfile(filepath=str(source))
    scene = bpy.context.scene
    render_views.configure(scene, 'BLENDER_EEVEE', 8)
    scene.render.image_settings.compression = 20
    bpy.context.view_layer.update()
    chair, lights = previous.chair_signature(), previous.light_signature(scene)
    data = bpy.data.cameras.new('Resolution capture lens')
    data.type, data.sensor_fit, data.sensor_width = 'PERSP', 'HORIZONTAL', 36.
    data.clip_start, data.clip_end = .03, 100.
    camera = bpy.data.objects.new('Resolution capture camera', data)
    scene.collection.objects.link(camera)
    scene.camera = camera
    specs = camera_specs(phase)
    records = [{**render_views.apply_camera(camera, spec), 'split': spec['split']} for spec in specs]
    meshes, hashes, checks = {}, {}, {}
    actor = None
    for row in rows:
        key = row['id']
        path = reference / 'cases' / key / 'reference/mesh.npz'
        hashes[key] = previous.digest(path)
        expected = row.get('reference_sha256', {}).get('mesh.npz')
        if expected and expected != hashes[key]:
            raise ValueError(f'The frozen reference mesh changed in {key}')
        mesh, topology = previous.load_mesh(path)
        if actor is None:
            actor, faces = previous.add_human(scene, mesh, topology), topology
        elif not np.array_equal(topology, faces):
            raise ValueError(f'SMPL-X topology changed in {key}')
        with np.load(path, allow_pickle=False) as store:
            joints = np.asarray(store['joints_m'], dtype=float)
        if joints.shape != (55, 3) or not np.isfinite(joints).all():
            raise ValueError(f'Invalid joint references in {key}')
        meshes[key], checks[key] = mesh, {}
        for spec, record in zip(specs, records, strict=True):
            render_views.apply_camera(camera, spec)
            checked = render_views.check_projection(scene, camera, record, np.vstack((joints, mesh[::50])))
            if checked['joint_in_frame_count'] != 55:
                raise ValueError(f'Joint projections leave frame in {key}/{record["id"]}')
            checks[key][record['id']] = {**checked, **previous.check_full_mesh(record, mesh)}
    return scene, camera, actor, specs, records, meshes, hashes, checks, chair, lights, previous.digest(source)


def render(phase, appearance):
    reference = STUDY / 'references' if phase == 'test' else MATERIAL / 'references'
    rows = previous.prepare_rows(reference, phase)
    root = STUDY / ('runtime/smoke/high' if phase == 'smoke' else 'captures/high')
    output = root / appearance
    scene, camera, actor, specs, records, meshes, hashes, checks, chair, lights, chair_sha = capture_scene(reference, rows, phase)
    materials = {'body': actor.data.materials[0], 'floor': scene.objects['Preview ground'].data.materials[0]}
    original = {key: previous.material_values(mat) for key, mat in materials.items()}
    paint = palettes(rows, phase)
    appearance_map = {row['family']: (original if appearance == 'standard' else paint[row['family']]) for row in rows}
    output.mkdir(parents=True, exist_ok=True)
    plan_path = output / f'{phase}_plan.json'
    plan = dict(phase=phase, appearance=appearance, blender_version=bpy.app.version_string,
                render_engine='BLENDER_EEVEE', samples=8, native=True, width=WIDTH, height=HEIGHT,
                chair_sha256=chair_sha, lights=lights, material_palette=appearance_map,
                examples_sha256=previous.digest(reference / 'examples.json'), camera_records=records,
                reference_mesh_sha256=hashes, renderer_sha256=previous.digest(Path(__file__)),
                case_families={row['id']: row['family'] for row in rows})
    if plan_path.exists() and previous.read_json(plan_path) != plan:
        raise ValueError(f'Previously established plan changed at {plan_path}')
    render_views.write_json(plan_path, plan)
    rendered, start = {}, perf_counter()
    for row in rows:
        case = row['id']
        actor.data.vertices.foreach_set('co', meshes[case].ravel())
        actor.data.update()
        for key, material in materials.items():
            previous.set_material(material, appearance_map[row['family']][key])
        view = output / 'cases' / case / 'views'
        (view / 'images').mkdir(parents=True, exist_ok=True)
        render_views.write_json(view / 'cameras.json', records)
        for spec, record in zip(specs, records, strict=True):
            if {**render_views.apply_camera(camera, spec), 'split': spec['split']} != record:
                raise ValueError(f'Camera calibration changed in {case}/{record["id"]}')
            image = view / record['image']
            if not render_views.complete_png(image):
                partial = image.with_suffix('.tmp.png')
                scene.render.filepath = str(partial)
                if 'FINISHED' not in bpy.ops.render.render(write_still=True) or not render_views.complete_png(partial):
                    raise RuntimeError(f'Incomplete native capture in {image}')
                partial.replace(image)
            rendered[image.relative_to(output).as_posix()] = previous.digest(image)
        print(f'{phase} {appearance}: {len(rendered)}/{len(rows) * len(records)} native images, last {case}', flush=True)

    if not all(np.array_equal(value, previous.chair_signature()[key]) for key, value in chair.items()):
        raise ValueError('The chair moved during rendering')
    if lights != previous.light_signature(scene):
        raise ValueError('Lighting changed during rendering')
    stats = [v for values in checks.values() for v in values.values()]
    render_views.write_json(output / f'{phase}_report.json',
                            dict(complete=True, image_count=len(rendered), images_sha256=rendered,
                                 width=WIDTH, height=HEIGHT, seconds=perf_counter() - start,
                                 chair_preserved=True, lights_preserved=True, capture_plan_sha256=previous.digest(plan_path),
                                 max_blender_projection_error_px=max(x['projection_max_px'] for x in stats),
                                 min_full_mesh_image_margin_px=min(x['minimum_border_px'] for x in stats)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('smoke', 'development', 'test'))
    parser.add_argument('--appearance', choices=APPEARANCES, action='append')
    args = parser.parse_args(sys.argv[sys.argv.index('--') + 1:])
    for appearance in args.appearance or APPEARANCES:
        render(args.phase, appearance)


if __name__ == '__main__':
    main()
