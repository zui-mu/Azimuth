"""Capture calibrated poses under two render-only appearances."""

import argparse
from math import cos, radians, sin
from pathlib import Path
import re
import sys
from time import perf_counter

import bpy
import numpy as np


STUDY = Path(__file__).resolve().parent
PROJECT = STUDY.parents[2]
TRAINING = STUDY.parent
sys.dont_write_bytecode = True
sys.path[:0] = [str(TRAINING / 'lower_body_material_contact_study'), str(PROJECT / 'code/blender')]
import render_material_contact as base
import render_views


WIDTH, HEIGHT = 256, 192
ROLES = {'train': 'train', 'val': 'val', 'test': 'holdout'}
COUNTS = {'train': 32, 'val': 16, 'test': 32}
APPEARANCES = ('plain', 'varied')
CAMERAS = {
    'train': ((-61, 10, 2.58, 32, -.6), (-31, 20, 2.64, 33, 1.2), (3, 13, 2.51, 32, -.5),
              (32, 8, 2.61, 33, .8), (61, 19, 2.67, 33, -.7)),
    'val': ((-66, 15, 2.68, 33, 1.2), (-33, 8, 2.49, 31, -.9), (0, 20, 2.61, 32, .3),
            (31, 22, 2.71, 33, -1.2), (56, 8, 2.56, 32, .7)),
    'test': ((-49, 13, 2.59, 33, -1.2), (6, 18, 2.56, 33, 1.1), (54, 14, 2.64, 32, -.4)),
}
PALETTES = {
    'train': (
        ((.47, .33, .25), (.12, .28, .32), (.19, .22, .27), (.38, .41, .56), (.63, .68, .72)),
        ((.26, .15, .09), (.48, .23, .10), (.16, .31, .24), (.59, .45, .34), (.47, .56, .52)),
        ((.62, .43, .32), (.20, .17, .32), (.40, .42, .38), (.31, .44, .47), (.62, .55, .47)),
        ((.37, .23, .16), (.42, .49, .24), (.17, .22, .31), (.62, .57, .44), (.36, .46, .56)),
    ),
    'val': (
        ((.55, .37, .29), (.19, .31, .48), (.42, .32, .40), (.34, .45, .37), (.54, .60, .62)),
        ((.32, .21, .12), (.43, .22, .33), (.25, .31, .34), (.49, .34, .33), (.61, .61, .49)),
    ),
    'test': (
        ((.30, .19, .14), (.22, .42, .30), (.37, .22, .13), (.43, .23, .34), (.56, .59, .57)),
        ((.67, .48, .38), (.40, .26, .20), (.19, .29, .41), (.33, .49, .56), (.61, .53, .47)),
        ((.40, .27, .19), (.30, .25, .38), (.37, .38, .20), (.56, .49, .37), (.44, .54, .58)),
        ((.51, .32, .20), (.25, .32, .37), (.36, .24, .27), (.38, .46, .43), (.66, .57, .51)),
    ),
}


def specs_for(phase):
    target = [0., .15, .24]
    for index, (az, el, radius, focal, roll) in enumerate(CAMERAS[phase], start=1):
        azimuth, elevation = radians(az), radians(el)
        offsets = (radius * cos(elevation) * sin(azimuth), radius * cos(elevation) * cos(azimuth),
                   radius * sin(elevation))
        yield dict(id=f'scene_{phase}_cam_{index:02d}', split=ROLES[phase], target=target,
                   location=[p + offset for p, offset in zip(target, offsets, strict=True)],
                   azimuth_deg=az, elevation_deg=el, distance_m=radius, lens_mm=focal,
                   roll_deg=roll, framing='whole')


def matched_rows(manifest, phase, smoke):
    rows = sorted((r for r in base.read_json(manifest)['examples'] if r['split'] == phase), key=lambda r: r['id'])
    names = {r['id'] for r in rows}
    if len(rows) != COUNTS[phase] or len(names) != len(rows) or any(not re.fullmatch(r'[\w-]+', n) for n in names):
        raise ValueError(f'Invalid case count or identifiers for {phase}')
    for family in {r['family'] for r in rows}:
        members = [r['action'] for r in rows if r['family'] == family]
        if sorted(members) != ['ground', 'left', 'reach', 'right']:
            raise ValueError(f'Invalid matched action family {family}')
    return [next(r for r in rows if r['action'] == 'reach')] if smoke else rows


def new_material(name, roughness=.68):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    base.set_material(mat, [.4, .4, .4, roughness])
    return mat


def backdrop(scene):
    collection = bpy.data.collections.new('Scene appearance backdrop')
    scene.collection.children.link(collection)
    pieces = []
    items = [('wall', (0., -1.40, .96), (8., .12, 2.82)),
             ('accent', (0., -1.328, .54), (7.98, .018, .25)),
             ('baseboard', (0., -1.30, -.39), (7.98, .03, .12)),
             ('panel', (-1.19, -1.316, 1.19), (.80, .035, .40))]
    for key, location, scale in items:
        bpy.ops.mesh.primitive_cube_add(size=1., location=location)
        obj = bpy.context.object
        obj.name, obj.scale = f'Scene variation {key}', scale
        for user in list(obj.users_collection):
            user.objects.unlink(obj)
        collection.objects.link(obj)
        material = new_material(f'Scene variation {key}')
        obj.data.materials.append(material)
        pieces.append((obj, material))
    return pieces


def garment_model(faces):
    model = PROJECT / 'model/smplx/SMPLX_NEUTRAL.npz'
    with np.load(model, allow_pickle=False) as archive:
        if not np.array_equal(faces, archive['f']):
            raise ValueError('Material mask expects the neutral SMPL-X topology')
        template = archive['v_template']
        rest = archive['J_regressor'] @ template
        centers = template[faces].mean(axis=1)
        skinning = archive['weights'][faces].mean(axis=1).argmax(axis=1)
    return centers, rest, skinning


def garment_slots(garments, long_sleeve):
    centers, rest, active = garments
    x, y = np.abs(centers[:, 0]), centers[:, 1]
    torso = np.isin(active, [0, 3, 6, 9, 13, 14, 16, 17]) & (y >= rest[0, 1] - .045) & (y < rest[12, 1] - .012)
    arm = np.isin(active, [16, 17, 18, 19, 20, 21]) & (x < (.555 if long_sleeve else .235))
    pants = np.isin(active, [0, 1, 2, 4, 5, 7, 8]) & (y < rest[0, 1] - .045) & (y > rest[7, 1] - .035)
    shoes = np.isin(active, [7, 8, 10, 11]) & (y <= rest[7, 1] - .035)
    slots = np.ones(len(centers), dtype=np.int32)
    slots[pants], slots[shoes], slots[torso | arm] = 3, 4, 2
    if set(slots) != {1, 2, 3, 4}:
        raise ValueError('Incomplete skin and garment segmentation')
    return slots


def prepare(rows, phase, smoke):
    chair_file = PROJECT / 'model/chair.blend'
    bpy.ops.wm.open_mainfile(filepath=str(chair_file))
    scene = bpy.context.scene
    render_views.WIDTH, render_views.HEIGHT = WIDTH, HEIGHT
    render_views.configure(scene, 'BLENDER_EEVEE', 8)
    scene.render.image_settings.compression = 20
    bpy.context.view_layer.update()
    before = base.chair_signature()
    lens = bpy.data.cameras.new('Appearance study lens')
    lens.type, lens.sensor_fit, lens.sensor_width = 'PERSP', 'HORIZONTAL', 36.
    lens.clip_start, lens.clip_end = .03, 100.
    camera = bpy.data.objects.new('Appearance study camera', lens)
    scene.collection.objects.link(camera)
    scene.camera = camera
    specs = list(specs_for(phase))
    if smoke:
        specs = specs[::4]
    records = [{**render_views.apply_camera(camera, s), 'split': ROLES[phase]} for s in specs]
    meshes, hashes, checks = {}, {}, {}
    actor = None
    for row in rows:
        name = row['id']
        path = STUDY / 'references/cases' / name / 'reference/mesh.npz'
        hashes[name] = base.digest(path)
        stamped = row.get('reference_sha256', {}).get('mesh.npz')
        if stamped and stamped != hashes[name]:
            raise ValueError(f'Changed input geometry in {name}')
        points, topology = base.load_mesh(path)
        if actor is None:
            actor, faces = base.add_human(scene, points, topology), topology
        elif not np.array_equal(topology, faces):
            raise ValueError(f'Changed body topology in {name}')
        with np.load(path, allow_pickle=False) as mesh:
            joints = np.asarray(mesh['joints_m'], dtype=float)
        if joints.shape != (55, 3) or not np.isfinite(joints).all():
            raise ValueError(f'Invalid reference joints in {name}')
        meshes[name], checks[name] = points, {}
        for spec, record in zip(specs, records, strict=True):
            render_views.apply_camera(camera, spec)
            checked = render_views.check_projection(scene, camera, record, np.vstack((joints, points[::50])))
            if checked['joint_in_frame_count'] != 55:
                raise ValueError(f'Camera crops the person in {name}/{record["id"]}')
            checks[name][record['id']] = checked | base.check_full_mesh(record, points)
    return scene, camera, actor, faces, specs, records, meshes, hashes, checks, before, base.digest(chair_file)


def full_style(scene, actor, faces):
    garments = garment_model(faces)
    ground = scene.objects['Preview ground'].data.materials[0]
    original_floor = base.material_values(ground)
    for name in ('Skin', 'Top', 'Trouser', 'Shoe'):
        actor.data.materials.append(new_material(f'Scene variation {name}'))
    pieces = backdrop(scene)
    lights = sorted((obj for obj in scene.objects if obj.type == 'LIGHT'), key=lambda obj: obj.name)
    return garments, ground, original_floor, pieces, lights, base.light_signature(scene)


def apply_style(actor, prepared, appearance, palette, index):
    garments, ground, original_floor, pieces, lights, original_lights = prepared
    skin, shirt, trouser, wall, floor = palette
    if appearance == 'plain':
        slots = np.zeros(len(actor.data.polygons), dtype=np.int32)
        base.set_material(ground, original_floor)
    else:
        slots = garment_slots(garments, index % 2 == 0)
        for mat, color in zip(list(actor.data.materials)[1:], (skin, shirt, trouser, (.06, .075, .09)), strict=True):
            base.set_material(mat, [*color, .59])
        base.set_material(ground, [*floor, .78])
    actor.data.polygons.foreach_set('material_index', slots)
    actor.data.update()
    detail = [wall, tuple(channel * .79 for channel in wall), (.32, .26, .23), tuple(1.1 * c for c in wall)]
    for (piece, mat), color in zip(pieces, detail, strict=True):
        piece.hide_render = appearance == 'plain'
        piece.location.x = (-.83 if index % 2 == 0 else 1.02) if piece.name.endswith('panel') else 0.
        base.set_material(mat, [*color, .77])
    for j, light in enumerate(lights):
        initial = original_lights[light.name]
        if appearance == 'plain':
            light.data.energy, light.data.color = initial['energy'], initial['color']
        else:
            warmth = ((1., .88, .76), (.78, .88, 1.), (1., .96, .88))[(index + j) % 3]
            light.data.energy = initial['energy'] * (.70 + .19 * ((index + 2 * j) % 4))
            light.data.color = warmth
    bpy.context.view_layer.update()
    return dict(lights=base.light_signature(actor.users_scene[0]), floor=base.material_values(ground),
                body_materials=[base.material_values(mat) for mat in actor.data.materials] if appearance != 'plain'
                else [base.material_values(actor.data.materials[0])],
                slot_faces=np.bincount(slots, minlength=5).tolist(),
                background=[dict(name=o.name, location=list(o.location), dimensions=list(o.dimensions),
                                 material=base.material_values(m)) for o, m in pieces if not o.hide_render])


def render(phase, appearances, smoke):
    references = STUDY / 'references'
    partial = references / 'examples_train.json'
    manifest = partial if phase == 'train' and partial.is_file() else references / 'examples.json'
    rows = matched_rows(manifest, phase, smoke)
    scene, camera, actor, faces, specs, records, meshes, hashes, checks, chair, chair_hash = prepare(rows, phase, smoke)
    prepared = full_style(scene, actor, faces)
    root = STUDY / ('runtime/smoke' if smoke else 'captures')
    families = {f: i for i, f in enumerate(sorted({r['family'] for r in rows}))}
    for appearance in appearances:
        output = root / appearance
        output.mkdir(parents=True, exist_ok=True)
        style_by_family = {f: apply_style(actor, prepared, appearance, PALETTES[phase][i % len(PALETTES[phase])], i)
                           for f, i in families.items()}
        plan_path = output / f'{phase}_plan.json'
        plan = dict(phase=phase, appearance=appearance, width=WIDTH, height=HEIGHT, samples=8,
                    render_engine='BLENDER_EEVEE', blender_version=bpy.app.version_string, chair_sha256=chair_hash,
                    reference_mesh_sha256=hashes, camera_records=records, family_appearance=style_by_family,
                    case_families={r['id']: r['family'] for r in rows}, actions={r['id']: r['action'] for r in rows},
                    renderer_sha256=base.digest(Path(__file__)), examples_sha256=base.digest(manifest))
        if plan_path.exists() and base.read_json(plan_path) != plan:
            raise ValueError(f'Existing capture plan changed for {plan_path}')
        render_views.write_json(plan_path, plan)
        captured, start = {}, perf_counter()
        for row in rows:
            name, index = row['id'], families[row['family']]
            actor.data.vertices.foreach_set('co', meshes[name].ravel())
            current_style = apply_style(actor, prepared, appearance, PALETTES[phase][index % len(PALETTES[phase])], index)
            if current_style != style_by_family[row['family']]:
                raise ValueError(f'Appearance changed within family {row["family"]}')
            target = output / 'cases' / name / 'views'
            (target / 'images').mkdir(parents=True, exist_ok=True)
            render_views.write_json(target / 'cameras.json', records)
            for spec, record in zip(specs, records, strict=True):
                if {**render_views.apply_camera(camera, spec), 'split': ROLES[phase]} != record:
                    raise ValueError(f'Camera changed during capture of {name}')
                image = target / record['image']
                if not render_views.complete_png(image):
                    pending = image.with_suffix('.tmp.png')
                    scene.render.filepath = str(pending)
                    if 'FINISHED' not in bpy.ops.render.render(write_still=True) or not render_views.complete_png(pending):
                        raise RuntimeError(f'Incomplete capture of {image}')
                    pending.replace(image)
                captured[image.relative_to(output).as_posix()] = base.digest(image)
            print(f'{phase} {appearance} {len(captured)}/{len(rows) * len(records)} {name}', flush=True)
        after = base.chair_signature()
        if chair.keys() != after.keys() or any(not np.array_equal(chair[k], after[k]) for k in chair):
            raise ValueError('Chair geometry changed during capture')
        metrics = [v for camera_checks in checks.values() for v in camera_checks.values()]
        render_views.write_json(output / f'{phase}_report.json', dict(
            complete=True, image_count=len(captured), images_sha256=captured, width=WIDTH, height=HEIGHT,
            chair_preserved=True, matched_appearance_within_family=True, capture_plan_sha256=base.digest(plan_path),
            projection_max_px=max(r['projection_max_px'] for r in metrics),
            minimum_border_px=min(r['minimum_border_px'] for r in metrics), seconds=perf_counter() - start))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=ROLES)
    parser.add_argument('--appearance', choices=APPEARANCES, action='append')
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args(sys.argv[sys.argv.index('--') + 1:])
    render(args.phase, args.appearance or APPEARANCES, args.smoke)


if __name__ == '__main__':
    main()
