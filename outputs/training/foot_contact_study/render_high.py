"""Render the same references at native 512 x 384 with preserved calibration."""
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
PRIOR = HERE.with_name('multifurniture_study')
sys.dont_write_bytecode = True
sys.path.insert(0,str(PRIOR))
import render_cases as old
from furniture import geometry, read, write


def digest(file):
    return sha256(file.read_bytes()).hexdigest()


def render(phase):
    root = HERE if phase=='fresh' else PRIOR
    data = root/'references'/f'{phase}.json'
    rows = read(data)['examples']
    furniture = sorted({row['furniture'] for row in rows})
    images = {}
    rigs = {}
    projection = 0.
    for offset,asset_id in enumerate(furniture):
        asset = geometry(root/'furniture'/asset_id)
        items = [row for row in rows if row['furniture']==asset_id]
        scene,_ = old.new_scene(asset)
        rv = old.render_views
        rv.WIDTH,rv.HEIGHT = 512,384
        rv.configure(scene,'BLENDER_EEVEE',8)
        camera = scene.camera
        camera.data.type = 'PERSP'
        camera.data.sensor_fit = 'HORIZONTAL'
        camera.data.sensor_width = 36.
        camera.data.clip_start = .03
        specs = list(old.specs(phase))
        records = [rv.apply_camera(camera,spec) for spec in specs]
        rigs[asset_id] = records
        file = root/'references/cases'/items[0]['id']/'reference/mesh.npz'
        vertices,faces = old.base.load_mesh(file)
        actor = old.base.add_human(scene,vertices,faces)
        setup = old.scene_tools.full_style(scene,actor,faces)
        for index,row in enumerate(items):
            file = root/'references/cases'/row['id']/'reference/mesh.npz'
            if digest(file)!=row['reference_sha256']['mesh.npz']:
                raise ValueError(f'Changed reference {row["id"]}')
            with np.load(file,allow_pickle=False) as mesh:
                vertices,joints = mesh['vertices'],mesh['joints_m']
            actor.data.vertices.foreach_set('co',vertices.ravel())
            actor.data.update()
            for look in ('plain','varied'):
                palettes = old.scene_tools.PALETTES['test' if phase=='fresh' else phase]
                ordinal = index//5+offset
                old.scene_tools.apply_style(actor,setup,look,palettes[ordinal%len(palettes)],ordinal)
                target = HERE/'captures'/look/'cases'/row['id']/'views'
                write(target/'cameras.json',records)
                write(target/'registration.json',dict(furniture=asset_id,world_from_furniture=np.eye(4).tolist()))
                for camera_row,spec in zip(records,specs,strict=True):
                    assert rv.apply_camera(camera,spec)==camera_row
                    quality = rv.check_projection(scene,camera,camera_row,np.vstack((joints,vertices[::50])))
                    assert quality['joint_in_frame_count']==55
                    projection = max(projection,quality['projection_max_px'])
                    file = target/camera_row['image']
                    file.parent.mkdir(exist_ok=True,parents=True)
                    if not rv.complete_png(file):
                        pending = file.with_suffix('.partial.png')
                        scene.render.filepath = str(pending)
                        if 'FINISHED' not in old.bpy.ops.render.render(write_still=True) or not rv.complete_png(pending):
                            raise RuntimeError(f'Invalid high resolution render {file}')
                        pending.replace(file)
                    images[file.relative_to(HERE).as_posix()] = digest(file)
        print('captured',phase,asset_id,len(images),flush=True)
    write(HERE/'captures'/f'{phase}.json',dict(manifest=digest(data),images=images,rigs=rigs,projection_max_px=projection))


if __name__=='__main__':
    old.RIGS['fresh'] = ((-61,17,2.84,30.8,.38),(7,24,2.96,30.2,-.5),(52,12,2.87,30.1,.2))
    phases = sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else ('train','val','test','fresh')
    for phase in phases:
        render(phase)
