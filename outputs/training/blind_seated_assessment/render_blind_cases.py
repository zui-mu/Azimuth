"""Render the frozen Azimuth assessment poses from three new calibrated cameras."""

import argparse
from hashlib import sha256
import json
from math import cos, radians, sin
from pathlib import Path
import re
import sys
from time import perf_counter

import bpy
import numpy as np


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def camera_specs():
    settings = (
        ('blind_front', 8., 4., 2.33, 33.),
        ('blind_oblique', -59., 14., 2.43, 33.5),
        ('blind_side', 91., 10., 2.53, 34.),
    )
    target = [0., .14, .235]
    for name, azimuth, elevation, radius, lens in settings:
        a, e = radians(azimuth), radians(elevation)
        offset = [radius * cos(e) * sin(a), radius * cos(e) * cos(a), radius * sin(e)]
        yield {'id': name, 'azimuth_deg': azimuth, 'elevation_deg': elevation, 'distance_m': radius,
               'target': target, 'location': [origin + move for origin, move in zip(target, offset)],
               'lens_mm': lens, 'framing': 'whole', 'roll_deg': 0.}


def full_mesh_framing(record, vertices):
    local = vertices @ np.asarray(record['R']).T + record['t']
    if np.min(local[:, 2]) <= .03:
        raise ValueError(f'Mesh behind near plane in {record["id"]}')
    homogeneous = local @ np.asarray(record['K']).T
    pixels = homogeneous[:, :2] / homogeneous[:, 2:]
    lower, upper = pixels.min(0), pixels.max(0)
    clearance = float(np.minimum(lower, [record['width'], record['height']] - upper).min())
    height = float(upper[1] - lower[1])
    if clearance < 3 or height < 70:
        raise ValueError(f'{record["id"]} has {clearance:.3f} px margin and {height:.3f} px subject height')
    return {'minimum_border_px': clearance, 'body_height_px': height,
            'bounds_px': [float(lower[0]), float(lower[1]), float(upper[0]), float(upper[1])]}


def run(project, stage):
    sys.path.insert(0, str(project / 'code' / 'blender'))
    from export_scene import add_human, chair_signature, load_mesh
    from render_views import apply_camera, check_projection, complete_png, configure, write_json

    pose_ids = read_json(stage / 'pose_ids.json')
    if (not isinstance(pose_ids, list) or len(pose_ids) != 12 or len(set(pose_ids)) != 12
            or any(not re.fullmatch(r'[a-zA-Z0-9_]+', name) for name in pose_ids)):
        raise ValueError('Expected 12 distinct safe pose IDs')

    source = project / 'model' / 'chair.blend'
    bpy.ops.wm.open_mainfile(filepath=str(source))
    scene = bpy.context.scene
    configure(scene, 'BLENDER_EEVEE', 16)
    bpy.context.view_layer.update()
    original_chair = chair_signature()
    camera_data = bpy.data.cameras.new('Blind assessment lens')
    camera_data.type = 'PERSP'
    camera_data.sensor_fit = 'HORIZONTAL'
    camera_data.sensor_width = 36.
    camera_data.clip_start, camera_data.clip_end = .03, 100.
    camera = bpy.data.objects.new('Blind assessment camera', camera_data)
    scene.collection.objects.link(camera)
    scene.camera = camera

    specs = list(camera_specs())
    records = [apply_camera(camera, spec) for spec in specs]
    actors = {}
    checks = {}
    mesh_topology = None
    for name in pose_ids:
        mesh_path = stage / 'cases' / name / 'reference' / 'mesh.npz'
        vertices, faces = load_mesh(mesh_path)
        if mesh_topology is None:
            mesh_topology = faces
        if not np.array_equal(faces, mesh_topology):
            raise ValueError(f'Reference topology differs for {name}')
        with np.load(mesh_path, allow_pickle=False) as mesh:
            joints = np.asarray(mesh['joints_m'], dtype=float)
        if joints.shape != (55, 3) or not np.isfinite(joints).all():
            raise ValueError(f'Invalid joints for {name}')
        actors[name] = vertices
        checks[name] = {}
        for spec, record in zip(specs, records, strict=True):
            apply_camera(camera, spec)
            checked = check_projection(scene, camera, record, np.vstack((joints, vertices[::50])))
            if checked['joint_in_frame_count'] != len(joints):
                raise ValueError(f'Incomplete joint framing at {name}/{record["id"]}')
            checks[name][record['id']] = {**checked, **full_mesh_framing(record, vertices)}

    plan = {'pose_ids': pose_ids, 'cameras': records, 'render_engine': 'BLENDER_EEVEE', 'samples': 16,
            'chair_sha256': digest(source),
            'reference_mesh_sha256': {name: digest(stage/'cases'/name/'reference/mesh.npz') for name in pose_ids},
            'recipe_sha256': digest(Path(__file__).resolve()),
            'selection': 'Three shared authored cameras. Verified on reference geometry before model inference.'}
    plan_path = stage / 'camera_plan.json'
    if plan_path.exists() and read_json(plan_path) != plan:
        raise ValueError('Existing camera plan differs from this capture; preserve its previous outputs')
    write_json(plan_path, plan)

    capture_start = perf_counter()
    actor = None
    checksums = {}
    for name in pose_ids:
        vertices = actors[name]
        if actor is None:
            actor = add_human(scene, vertices, mesh_topology)
        else:
            actor.data.vertices.foreach_set('co', vertices.ravel())
            actor.data.update()
        capture = stage / 'cases' / name / 'full'
        image_dir = capture / 'images'
        image_dir.mkdir(parents=True, exist_ok=True)
        write_json(capture / 'cameras.json', records)
        for spec, record in zip(specs, records, strict=True):
            if apply_camera(camera, spec) != record:
                raise ValueError(f'Calibration changed for {name}/{record["id"]}')
            png = capture / record['image']
            if not complete_png(png):
                temporary = png.with_name(f'{png.stem}.tmp.png')
                scene.render.filepath = str(temporary)
                if 'FINISHED' not in bpy.ops.render.render(write_still=True) or not complete_png(temporary):
                    raise RuntimeError(f'Render failed: {png}')
                temporary.replace(png)
            checksums[png.relative_to(stage).as_posix()] = digest(png)
        print(f'Rendered {name} ({len(checksums)}/36)', flush=True)

    final_chair = chair_signature()
    if final_chair.keys() != original_chair.keys() or any(not np.array_equal(final_chair[k], v) for k, v in original_chair.items()):
        raise RuntimeError('Chair geometry changed during capture')
    all_checks = [values for by_camera in checks.values() for values in by_camera.values()]
    report = {'complete': True, 'image_count': len(checksums), 'camera_plan_sha256': digest(plan_path),
              'max_blender_projection_error_px': max(row['projection_max_px'] for row in all_checks),
              'min_full_mesh_image_margin_px': min(row['minimum_border_px'] for row in all_checks),
              'min_full_mesh_body_height_px': min(row['body_height_px'] for row in all_checks),
              'chair_preserved': True, 'checks': checks, 'image_sha256': checksums,
              'seconds': perf_counter() - capture_start}
    write_json(stage / 'render_report.json', report)
    print(f'Completed {len(checksums)} full-frame renders.', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', required=True, type=Path)
    parser.add_argument('--stage', type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args(sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else [])
    run(args.project.resolve(), args.stage.resolve())
