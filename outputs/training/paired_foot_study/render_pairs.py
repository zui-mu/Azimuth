"""Render each pose family from identical calibrated cameras and under two looks."""
import argparse
from hashlib import sha256
from pathlib import Path
import sys

import bpy
import numpy as np

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(HERE.with_name('multifurniture_study')))
import render_cases as renderer
from furniture import geometry, read, write

RIGS = {
    'train': ((-68, 15, 2.88, 30.1, -.2), (-41, 18, 2.84, 30.1, .4), (-17, 12, 2.79, 30., 0.),
              (15, 16, 2.87, 30.2, -.3), (42, 10, 2.92, 30.4, .4), (67, 19, 2.94, 30.2, -.4)),
    'val': ((-55, 14, 2.83, 30.6, .25), (3, 21, 2.89, 30.4, -.1), (56, 12, 2.91, 30.3, .2)),
    'test': ((-60, 11, 2.82, 30.5, -.1), (9, 20, 2.93, 30.2, .15), (46, 17, 2.90, 30.6, -.2)),
}
STYLES = ('plain', 'varied')


def render(phase):
    manifest = HERE / 'references' / f'{phase}.json'
    rows = read(manifest)['examples']
    split = 'train' if phase == 'smoke' else phase
    images, rigs = {}, {}
    maximum_projection_error = 0.
    names = sorted({row['furniture'] for row in rows}, key=lambda name: (not name.startswith('bench'), name))
    for ordinal, name in enumerate(names):
        items = [row for row in rows if row['furniture'] == name]
        grouping = {name: idx for idx, name in enumerate(sorted({x['family'] for x in items}))}
        asset = geometry(HERE / 'furniture' / name)
        scene, _ = renderer.new_scene(asset)
        rv = renderer.render_views
        rv.WIDTH, rv.HEIGHT = 512, 384
        rv.configure(scene, 'BLENDER_EEVEE', 8)
        camera = scene.camera
        camera.data.type = 'PERSP'
        camera.data.sensor_fit = 'HORIZONTAL'
        camera.data.sensor_width = 36.
        camera.data.clip_start = .03
        # Shift each asset's camera group while retaining a front and two side views.
        renderer.RIGS[split] = tuple((yaw + ordinal*1.3, el + ordinal*.35, radius, lens, roll)
                                     for yaw, el, radius, lens, roll in RIGS[split])
        specs = list(renderer.specs(split))
        for spec in specs:
            spec['id'] = spec['id'].replace('multifurniture', name)
        cameras = [rv.apply_camera(camera, spec) for spec in specs]
        rigs[name] = cameras
        first = HERE / 'references/cases' / items[0]['id'] / 'reference/mesh.npz'
        vertices, faces = renderer.base.load_mesh(first)
        actor = renderer.base.add_human(scene, vertices, faces)
        setup = renderer.scene_tools.full_style(scene, actor, faces)
        palettes = renderer.scene_tools.PALETTES[split]
        for row in items:
            file = HERE / 'references/cases' / row['id'] / 'reference/mesh.npz'
            if sha256(file.read_bytes()).hexdigest() != row['reference_sha256']['mesh.npz']:
                raise ValueError(f'Changed source mesh: {file}')
            with np.load(file, allow_pickle=False) as mesh:
                if not np.array_equal(mesh['faces'], faces):
                    raise ValueError(f'Expected identical SMPL-X topology: {file}')
                vertices, joints = mesh['vertices'], mesh['joints_m']
            actor.data.vertices.foreach_set('co', vertices.ravel())
            actor.data.update()
            group = grouping[row['family']] + ordinal
            for look in STYLES:
                renderer.scene_tools.apply_style(actor, setup, look, palettes[group % len(palettes)], group)
                folder = HERE / 'captures' / look / 'cases' / row['id'] / 'views'
                write(folder / 'cameras.json', cameras)
                write(folder / 'registration.json', dict(furniture=name, world_from_furniture=np.eye(4).tolist()))
                for record, spec in zip(cameras, specs, strict=True):
                    if rv.apply_camera(camera, spec) != record:
                        raise ValueError('Camera changed during rendering')
                    check = rv.check_projection(scene, camera, record, np.vstack((joints, vertices[::50])))
                    if check['joint_in_frame_count'] != 55:
                        raise ValueError(f'Camera misses joints in {row["id"]}')
                    maximum_projection_error = max(maximum_projection_error, check['projection_max_px'])
                    image = folder / record['image']
                    image.parent.mkdir(parents=True, exist_ok=True)
                    if not rv.complete_png(image):
                        temporary = image.with_suffix('.pending.png')
                        scene.render.filepath = str(temporary)
                        if 'FINISHED' not in bpy.ops.render.render(write_still=True) or not rv.complete_png(temporary):
                            raise RuntimeError(f'Invalid render: {image}')
                        temporary.replace(image)
                    images[image.relative_to(HERE).as_posix()] = sha256(image.read_bytes()).hexdigest()
        print('rendered', phase, name, len(images), flush=True)
    write(HERE / 'captures' / f'{phase}.json', dict(
        manifest=sha256(manifest.read_bytes()).hexdigest(), rigs=rigs, images=images,
        projection_max_px=maximum_projection_error))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phases', nargs='+', choices=(*RIGS, 'smoke'))
    for phase in parser.parse_args(sys.argv[sys.argv.index('--') + 1:]).phases:
        render(phase)
