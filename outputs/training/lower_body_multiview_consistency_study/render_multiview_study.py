"""Render matched multiview observations with disjoint calibration splits."""

import argparse
from math import cos, radians, sin
from pathlib import Path
import sys
from time import perf_counter

import bpy
import numpy as np


STUDY = Path(__file__).resolve().parent
PROJECT = STUDY.parents[2]
TRAINING = STUDY.parent
MATERIAL = TRAINING / 'lower_body_material_contact_study'
RESOLUTION = TRAINING / 'lower_body_resolution_study'
sys.dont_write_bytecode = True
sys.path.insert(0, str(MATERIAL))
import render_material_contact as previous
import render_views


WIDTH, HEIGHT = 256, 192
APPEARANCES = ('standard', 'varied')
ROLES = {'train': 'train', 'val': 'val', 'test': 'holdout'}
ADDED = {
    'train': ((-72, 11, 2.60, 33, -.6), (72, 14, 2.63, 33, 1.0),
              (-16, 25, 2.63, 34, -.5), (30, 20, 2.60, 34, .7)),
    'val': ((-64, 6, 2.58, 32.5, .8), (-38, 19, 2.59, 32, -1.1),
            (-3, 13, 2.41, 31.5, .5), (34, 26, 2.71, 34, -.6), (60, 15, 2.60, 33, 1.2)),
    'test': ((-49, 8, 2.50, 32.5, -1.2), (7, 22, 2.63, 34, .8),
             (53, 7, 2.55, 33, 1.0)),
}
TEST_BODY = ((.31, .20, .29, .48), (.47, .51, .32, .66), (.18, .39, .44, .73), (.59, .43, .39, .58))
TEST_FLOOR = ((.28, .35, .43, .64), (.42, .36, .27, .88), (.36, .42, .33, .57), (.56, .50, .42, .42))


def camera_specs(phase):
    target = [.004, .165, .231]
    result = []
    if phase == 'train':
        plan = previous.read_json(RESOLUTION / 'captures/low/standard/development_plan.json')
        result.extend(camera['capture'] for camera in plan['camera_records'])
        if len(result) != 5 or any(spec['split'] != 'train' for spec in result):
            raise ValueError('Expected five prior training camera specs')
    for index, (az, el, distance, focal, roll) in enumerate(ADDED[phase], start=1):
        angle, elevation = radians(az), radians(el)
        offset = [distance * cos(elevation) * sin(angle), distance * cos(elevation) * cos(angle),
                  distance * sin(elevation)]
        result.append(dict(id=f'mv_{phase}_{index:02d}', split=ROLES[phase], target=target,
                           location=[a + b for a, b in zip(target, offset, strict=True)],
                           azimuth_deg=az, elevation_deg=el, distance_m=distance,
                           lens_mm=focal, roll_deg=roll, framing='whole'))
    return result


def pose_key(camera):
    return tuple(np.round(np.r_[np.asarray(camera['R']).ravel(), camera['t']], 6).tolist())


def camera_records(camera, phase, smoke):
    specs = {role: camera_specs(role) for role in ROLES}
    records = {role: [{**render_views.apply_camera(camera, spec), 'split': spec['split']} for spec in group]
               for role, group in specs.items()}
    forbidden = set()
    archived = (
        TRAINING / 'lower_body_lift_study/dataset/capture_plan.json',
        TRAINING / 'lower_body_appearance_study/captures/fresh_eevee/capture_plan.json',
        MATERIAL / 'captures/standard/test_plan.json',
        RESOLUTION / 'captures/high/standard/test_plan.json',
        TRAINING / 'blind_seated_assessment/camera_plan.json',
    )
    for path in archived:
        plan = previous.read_json(path)
        if isinstance(plan, dict):
            for key in ('camera_records', 'cameras'):
                cameras = plan.get(key, [])
                if isinstance(cameras, list):
                    forbidden.update(pose_key(record) for record in cameras
                                     if isinstance(record, dict) and 'R' in record and 't' in record
                                     and record.get('split') != 'train')
    used = set()
    for role, group in records.items():
        keys = {pose_key(record) for record in group}
        if len(keys) != len(group) or keys & (used | forbidden):
            raise ValueError(f'Duplicate or archived holdout camera in {role}')
        used |= keys
    if smoke:
        return specs[phase][-1:], records[phase][-1:]
    return specs[phase], records[phase]


def matching_rows(reference, phase, smoke):
    all_rows = previous.read_json(reference / 'examples.json')['examples']
    rows = sorted((row for row in all_rows if row['split'] == phase), key=lambda row: row['id'])
    expected = {'train': 24, 'val': 12, 'test': 24}[phase]
    if len(rows) != expected or len({row['id'] for row in rows}) != expected:
        raise ValueError(f'Expected {expected} distinct cases for {phase}')
    for family in {row['family'] for row in rows}:
        members = [row['state'] for row in rows if row['family'] == family]
        if len(members) != 3 or set(members) != {'ground', 'left', 'right'}:
            raise ValueError(f'Broken matched family {family}')
    return rows[:1] if smoke else rows


def palette(rows, phase):
    if phase == 'train':
        plan = previous.read_json(RESOLUTION / 'captures/high/varied/development_plan.json')
        return plan['material_palette']
    if phase == 'val':
        return previous.palette_assignments(rows, False)
    families = sorted({row['family'] for row in rows})
    return {family: {'body': list(TEST_BODY[i % len(TEST_BODY)]),
                     'floor': list(TEST_FLOOR[(i + i // len(TEST_BODY) + 1) % len(TEST_FLOOR)])}
            for i, family in enumerate(families)}


def prepare(reference, rows, phase, smoke):
    render_views.WIDTH, render_views.HEIGHT = WIDTH, HEIGHT
    chair_file = PROJECT / 'model/chair.blend'
    bpy.ops.wm.open_mainfile(filepath=str(chair_file))
    scene = bpy.context.scene
    render_views.configure(scene, 'BLENDER_EEVEE', 8)
    scene.render.image_settings.compression = 20
    scene.render.image_settings.color_mode = 'RGB'
    bpy.context.view_layer.update()
    before = previous.chair_signature(), previous.light_signature(scene)
    lens = bpy.data.cameras.new('Multiview training lens')
    lens.type, lens.sensor_fit, lens.sensor_width = 'PERSP', 'HORIZONTAL', 36
    lens.clip_start, lens.clip_end = .03, 100
    camera = bpy.data.objects.new('Multiview training camera', lens)
    scene.collection.objects.link(camera)
    scene.camera = camera
    specs, records = camera_records(camera, phase, smoke)
    meshes, hashes, checks = {}, {}, {}
    actor = None
    for row in rows:
        name = row['id']
        path = reference / 'cases' / name / 'reference/mesh.npz'
        hashes[name] = previous.digest(path)
        expected = row.get('reference_sha256', {}).get('mesh.npz')
        if expected and expected != hashes[name]:
            raise ValueError(f'Pose mesh fingerprint changed for {name}')
        points, mesh_faces = previous.load_mesh(path)
        if actor is None:
            actor, faces = previous.add_human(scene, points, mesh_faces), mesh_faces
        elif not np.array_equal(faces, mesh_faces):
            raise ValueError(f'SMPL-X topology changed in {name}')
        with np.load(path, allow_pickle=False) as mesh:
            joints = np.asarray(mesh['joints_m'], dtype=float)
        if joints.shape != (55, 3) or not np.isfinite(joints).all():
            raise ValueError(f'Unusable metric joints in {name}')
        meshes[name], checks[name] = points, {}
        sample = np.vstack((joints, points[::50]))
        for spec, record in zip(specs, records, strict=True):
            render_views.apply_camera(camera, spec)
            checked = render_views.check_projection(scene, camera, record, sample)
            if checked['joint_in_frame_count'] != 55:
                raise ValueError(f'Camera crops the person in {name}/{record["id"]}')
            checks[name][record['id']] = checked | previous.check_full_mesh(record, points)
    return scene, camera, actor, specs, records, meshes, hashes, checks, before, previous.digest(chair_file)


def render(phase, appearances, smoke):
    reference = MATERIAL / 'references' if phase == 'train' else STUDY / 'references'
    rows = matching_rows(reference, phase, smoke)
    scene, camera, actor, specs, records, meshes, hashes, checks, before, chair_hash = prepare(
        reference, rows, phase, smoke)
    materials = {'body': actor.data.materials[0], 'floor': scene.objects['Preview ground'].data.materials[0]}
    original = {key: previous.material_values(material) for key, material in materials.items()}
    changes = palette(rows, phase)
    root = STUDY / ('runtime/smoke' if smoke else 'captures')
    for appearance in appearances:
        output = root / appearance
        output.mkdir(parents=True, exist_ok=True)
        colors = {row['family']: original if appearance == 'standard' else changes[row['family']] for row in rows}
        plan_path = output / f'{phase}_plan.json'
        plan = dict(phase=phase, appearance=appearance, width=WIDTH, height=HEIGHT,
                    blender_version=bpy.app.version_string, render_engine='BLENDER_EEVEE', samples=8, lights=before[1],
                    chair_sha256=chair_hash, material_palette=colors, camera_records=records, reference_mesh_sha256=hashes,
                    examples_sha256=previous.digest(reference / 'examples.json'), renderer_sha256=previous.digest(Path(__file__)),
                    case_families={row['id']: row['family'] for row in rows})
        if plan_path.exists() and previous.read_json(plan_path) != plan:
            raise ValueError(f'Established capture plan changed at {plan_path}')
        render_views.write_json(plan_path, plan)
        rendered, start = {}, perf_counter()
        for row in rows:
            name = row['id']
            actor.data.vertices.foreach_set('co', meshes[name].ravel())
            actor.data.update()
            for key, material in materials.items():
                previous.set_material(material, colors[row['family']][key])
            where = output / 'cases' / name / 'views'
            (where / 'images').mkdir(parents=True, exist_ok=True)
            render_views.write_json(where / 'cameras.json', records)
            for spec, record in zip(specs, records, strict=True):
                if {**render_views.apply_camera(camera, spec), 'split': spec['split']} != record:
                    raise ValueError(f'Camera changed at {name}/{record["id"]}')
                image = where / record['image']
                if not render_views.complete_png(image):
                    partial = image.with_suffix('.tmp.png')
                    scene.render.filepath = str(partial)
                    if 'FINISHED' not in bpy.ops.render.render(write_still=True) or not render_views.complete_png(partial):
                        raise RuntimeError(f'Incomplete Eevee capture {image}')
                    partial.replace(image)
                rendered[image.relative_to(output).as_posix()] = previous.digest(image)
            print(f'{phase} {appearance} {len(rendered)}/{len(rows) * len(records)} {name}', flush=True)
        chair, lights = before
        after = previous.chair_signature()
        if chair.keys() != after.keys() or any(not np.array_equal(chair[k], after[k]) for k in chair):
            raise ValueError('Chair geometry changed during capture')
        if lights != previous.light_signature(scene):
            raise ValueError('Lighting changed during capture')
        values = [check for each in checks.values() for check in each.values()]
        render_views.write_json(output / f'{phase}_report.json', dict(
            complete=True, image_count=len(rendered), images_sha256=rendered, width=WIDTH, height=HEIGHT,
            chair_preserved=True, lights_preserved=True, capture_plan_sha256=previous.digest(plan_path),
            projection_max_px=max(a['projection_max_px'] for a in values),
            minimum_border_px=min(a['minimum_border_px'] for a in values), seconds=perf_counter() - start))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('smoke', *ROLES))
    parser.add_argument('--appearance', choices=APPEARANCES, action='append')
    args = parser.parse_args(sys.argv[sys.argv.index('--') + 1:])
    render('train' if args.phase == 'smoke' else args.phase, args.appearance or APPEARANCES, args.phase == 'smoke')


if __name__ == '__main__':
    main()
