"""Render calibrated paired RGB for the direct arm rotation experiment."""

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
SCENE_STUDY = STUDY.parent / 'lower_body_scene_appearance_study'
sys.dont_write_bytecode = True
sys.path.insert(0, str(SCENE_STUDY))
import render_scene_appearance as scene_tools

base = scene_tools.base
render_views = scene_tools.render_views
WIDTH, HEIGHT = 256, 192
SAMPLES = 8
APPEARANCES = ('plain', 'varied')
PHASES = {
    'pilot': ('train', 'train', 'examples_pilot.json', 4),
    'train': ('train', 'train', 'examples_train.json', 20),
    'val': ('val', 'val', 'examples_dev.json', 4),
    'test': ('test', 'holdout', 'examples.json', 8),
}
ACTIONS = {'base', 'forward', 'side', 'high', 'bend'}
# (yaw, elevation, distance, lens, roll). The rig is unchanged between pilot and train.
CAMERAS = {
    'train': ((-69., 8., 2.81, 31., -.7), (-41., 21., 2.86, 31.5, 1.2),
              (-13., 14., 2.77, 30., -.5), (12., 9., 2.84, 31., .5),
              (41., 18., 2.88, 31.5, -.8), (69., 12., 2.80, 31., 1.1)),
    'val': ((-55., 14., 2.84, 31., 1.1), (0., 22., 2.88, 30.5, -.6),
            (57., 10., 2.77, 30.5, .7)),
    'test': ((-62., 17., 2.90, 30.5, -.8), (7., 10., 2.79, 30., .8),
             (58., 24., 2.91, 30.5, -.4)),
}


def rows_for_phase(phase):
    split, _, name, count = PHASES[phase]
    manifest = STUDY / 'references' / name
    if phase == 'val' and not manifest.exists():
        manifest = manifest.with_name('examples.json')
    rows = sorted((r for r in base.read_json(manifest)['examples'] if r['split'] == split),
                  key=lambda r: (r['family'], r['id']))
    names = {r['id'] for r in rows}
    families = sorted({r['family'] for r in rows})
    if (len(rows) != 5 * count or len(names) != len(rows) or len(families) != count
            or any(not re.fullmatch(r'[a-zA-Z0-9_-]+', n) for n in names)):
        raise ValueError(f'Invalid case count or identifiers for {phase}')
    for family in families:
        actions = [r['action'] for r in rows if r['family'] == family]
        if len(actions) != len(ACTIONS) or set(actions) != ACTIONS:
            raise ValueError(f'Invalid action family {family}: {actions}')
    return manifest, rows, families


def specs_for(phase):
    split, role = PHASES[phase][:2]
    target = (0., .15, .31)
    for idx, (yaw, elevation, radius, focal, roll) in enumerate(CAMERAS[split], 1):
        az, el = radians(yaw), radians(elevation)
        offsets = (radius * cos(el) * sin(az), radius * cos(el) * cos(az), radius * sin(el))
        yield dict(id=f'direct_arm_{split}_cam_{idx:02d}', split=role, target=list(target),
                   location=[p + off for p, off in zip(target, offsets, strict=True)],
                   azimuth_deg=yaw, elevation_deg=elevation, distance_m=radius,
                   lens_mm=focal, roll_deg=roll, framing='whole')


def open_scene(rows, specs):
    chair_path = PROJECT / 'model/chair.blend'
    bpy.ops.wm.open_mainfile(filepath=str(chair_path))
    scene = bpy.context.scene
    render_views.WIDTH, render_views.HEIGHT = WIDTH, HEIGHT
    render_views.configure(scene, 'BLENDER_EEVEE', SAMPLES)
    scene.render.image_settings.compression = 20
    bpy.context.view_layer.update()
    chair = base.chair_signature()
    lens = bpy.data.cameras.new('Direct arm lens')
    lens.type, lens.sensor_fit, lens.sensor_width = 'PERSP', 'HORIZONTAL', 36.
    lens.clip_start, lens.clip_end = .03, 100.
    camera = bpy.data.objects.new('Direct arm camera', lens)
    scene.collection.objects.link(camera)
    scene.camera = camera
    records = [{**render_views.apply_camera(camera, spec), 'split': spec['split']} for spec in specs]
    reference_meshes, mesh_hashes, diagnostics = {}, {}, {}
    actor = None
    for row in rows:
        name = row['id']
        path = STUDY / 'references/cases' / name / 'reference/mesh.npz'
        stamp = base.digest(path)
        expected = row.get('reference_sha256', {}).get('mesh.npz')
        if expected and stamp != expected:
            raise ValueError(f'Reference mesh changed in {name}')
        vertices, topology = base.load_mesh(path)
        if actor is None:
            actor, faces = base.add_human(scene, vertices, topology), topology
        elif not np.array_equal(topology, faces):
            raise ValueError(f'Changed body topology in {name}')
        with np.load(path, allow_pickle=False) as mesh:
            joints = np.asarray(mesh['joints_m'], dtype=float)
        if joints.shape != (55, 3) or not np.isfinite(joints).all():
            raise ValueError(f'Invalid reference joints in {name}')
        for spec, record in zip(specs, records, strict=True):
            render_views.apply_camera(camera, spec)
            metrics = render_views.check_projection(scene, camera, record, np.vstack((joints, vertices[::50])))
            if metrics['joint_in_frame_count'] != 55:
                raise ValueError(f'Camera crops the person in {name}/{record["id"]}')
            diagnostics[name, record['id']] = metrics | base.check_full_mesh(record, vertices)
        reference_meshes[name], mesh_hashes[name] = vertices, stamp
    return scene, camera, actor, faces, records, reference_meshes, mesh_hashes, diagnostics, chair, base.digest(chair_path)


def render(phase, appearances, smoke):
    manifest, rows, families = rows_for_phase(phase)
    specs = list(specs_for(phase))
    if smoke:
        rows = [next(r for r in rows if r['action'] == 'high')]
        specs = specs[::3]
    family_index = {family: index for index, family in enumerate(families)}
    (scene, camera, actor, faces, records, meshes, hashes, checks, chair,
     chair_hash) = open_scene(rows, specs)
    style = scene_tools.full_style(scene, actor, faces)
    root = STUDY / ('runtime/smoke' if smoke else 'captures')
    palette = scene_tools.PALETTES[PHASES[phase][0]]
    active_families = sorted({r['family'] for r in rows})
    source_files = [Path(__file__), SCENE_STUDY / 'render_scene_appearance.py', Path(base.__file__),
                    Path(render_views.__file__)]
    source_hashes = {p.relative_to(PROJECT).as_posix(): base.digest(p) for p in source_files}
    for appearance in appearances:
        output = root / appearance
        output.mkdir(parents=True, exist_ok=True)
        styles = {f: scene_tools.apply_style(actor, style, appearance, palette[family_index[f] % len(palette)],
                                             family_index[f]) for f in active_families}
        plan_path = output / f'{phase}_plan.json'
        plan = dict(phase=phase, appearance=appearance, width=WIDTH, height=HEIGHT, samples=SAMPLES,
                    render_engine='BLENDER_EEVEE', blender_version=bpy.app.version_string,
                    chair_sha256=chair_hash, reference_mesh_sha256=hashes, camera_records=records,
                    family_appearance=styles, case_families={r['id']: r['family'] for r in rows},
                    actions={r['id']: r['action'] for r in rows}, sources_sha256=source_hashes,
                    examples_path=manifest.relative_to(STUDY).as_posix(), examples_sha256=base.digest(manifest))
        if plan_path.exists() and base.read_json(plan_path) != plan:
            raise ValueError(f'Existing capture plan changed for {plan_path}')
        render_views.write_json(plan_path, plan)
        captured, start = {}, perf_counter()
        pilot_path = output / 'pilot_report.json'
        pilot_hashes = base.read_json(pilot_path)['images_sha256'] if phase == 'train' and pilot_path.is_file() else {}
        pilot_plan = base.read_json(output / 'pilot_plan.json') if pilot_hashes else None
        if pilot_plan and (pilot_plan['camera_records'] != records or pilot_plan['sources_sha256'] != source_hashes
                           or any(hashes.get(k) != v for k, v in pilot_plan['reference_mesh_sha256'].items())
                           or any(styles.get(k) != v for k, v in pilot_plan['family_appearance'].items())):
            raise ValueError('Pilot and production training are not paired')
        for row in rows:
            name, index = row['id'], family_index[row['family']]
            actor.data.vertices.foreach_set('co', meshes[name].ravel())
            signature = scene_tools.apply_style(actor, style, appearance, palette[index % len(palette)], index)
            if signature != styles[row['family']]:
                raise ValueError(f'Appearance changed within family {row["family"]}')
            target = output / 'cases' / name / 'views'
            (target / 'images').mkdir(parents=True, exist_ok=True)
            known_camera = target / 'cameras.json'
            if known_camera.is_file() and base.read_json(known_camera) != records:
                raise ValueError(f'Existing per-case camera changed in {name}')
            render_views.write_json(known_camera, records)
            for spec, record in zip(specs, records, strict=True):
                if {**render_views.apply_camera(camera, spec), 'split': spec['split']} != record:
                    raise ValueError(f'Camera changed during capture of {name}')
                image = target / record['image']
                key = image.relative_to(output).as_posix()
                if not render_views.complete_png(image):
                    pending = image.with_suffix('.tmp.png')
                    scene.render.filepath = str(pending)
                    if 'FINISHED' not in bpy.ops.render.render(write_still=True) or not render_views.complete_png(pending):
                        raise RuntimeError(f'Incomplete capture of {image}')
                    pending.replace(image)
                captured[key] = base.digest(image)
                if key in pilot_hashes and captured[key] != pilot_hashes[key]:
                    raise ValueError(f'Pilot frame bytes changed in {image}')
            print(f'{phase} {appearance} {len(captured)}/{len(rows) * len(records)} {name}', flush=True)
        after = base.chair_signature()
        if chair.keys() != after.keys() or any(not np.array_equal(chair[k], after[k]) for k in chair):
            raise ValueError('Chair geometry changed during capture')
        render_views.write_json(output / f'{phase}_report.json', dict(
            complete=True, image_count=len(captured), images_sha256=captured, width=WIDTH, height=HEIGHT,
            chair_preserved=True, matched_appearance_within_family=True, capture_plan_sha256=base.digest(plan_path),
            projection_max_px=max(r['projection_max_px'] for r in checks.values()),
            minimum_border_px=min(r['minimum_border_px'] for r in checks.values()), seconds=perf_counter() - start))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=PHASES)
    parser.add_argument('--appearance', choices=APPEARANCES, action='append')
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args(sys.argv[sys.argv.index('--') + 1:])
    render(args.phase, args.appearance or APPEARANCES, args.smoke)


if __name__ == '__main__':
    main()
