"""Render existing poses against disjoint training, validation, and test wall colors."""
import argparse
from pathlib import Path
import sys

import bpy
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from render_conditions import PRIOR, digest, geometry, old, read, write

SOURCE = HERE.with_name('multifurniture_study')
STUDY = HERE/'wall_training'
WALLS = {
    'train': ((.65,.38,.27),(.085,.28,.23)),
    'val': ((.72,.61,.36),(.15,.23,.39)),
    'test': ((.53,.33,.46),(.17,.35,.46)),
}


def render(split):
    rows = [row for row in read(SOURCE/'references'/f'{split}.json')['examples']
            if row['action'] in ('base','reach','combined')
            and (split!='train' or row['family'].endswith(('_01','_02')))]
    report = {}
    for furniture in sorted({row['furniture'] for row in rows}):
        asset = geometry(SOURCE/'furniture'/furniture)
        group = [row for row in rows if row['furniture']==furniture]
        scene,_ = old.new_scene(asset)
        rv = old.render_views
        rv.WIDTH,rv.HEIGHT = 512,384
        rv.configure(scene,'BLENDER_EEVEE',8)
        camera = scene.camera
        camera.data.type,camera.data.sensor_fit,camera.data.sensor_width = 'PERSP','HORIZONTAL',36.
        camera.data.clip_start = .03
        first_file = SOURCE/'references/cases'/group[0]['id']/'reference/mesh.npz'
        vertices,faces = old.base.load_mesh(first_file)
        actor = old.base.add_human(scene,vertices,faces)
        setup = old.scene_tools.full_style(scene,actor,faces)
        old.scene_tools.apply_style(actor,setup,'plain',old.scene_tools.PALETTES[split][0],0)
        wall,mat = setup[3][0]
        wall.location.y = -2.15
        wall.hide_render = False
        for row in group:
            ref = SOURCE/'references/cases'/row['id']/'reference/mesh.npz'
            assert digest(ref)==row['reference_sha256']['mesh.npz']
            with np.load(ref,allow_pickle=False) as data:
                actor.data.vertices.foreach_set('co',data['vertices'].ravel())
                actor.data.update()
                points = np.vstack((data['joints_m'],data['vertices'][::50]))
            original = PRIOR/'captures/plain/cases'/row['id']/'views'
            cameras = read(original/'cameras.json')
            for look,color in zip(('wall_1','wall_2'),WALLS[split],strict=True):
                old.base.set_material(mat,[*color,.82])
                target = STUDY/'captures'/look/row['id']/'views'
                write(target/'cameras.json',cameras)
                write(target/'registration.json',read(original/'registration.json'))
                for record in cameras:
                    assert rv.apply_camera(camera,record['capture']) == record
                    assert rv.check_projection(scene,camera,record,points)['joint_in_frame_count']==55
                    path = target/record['image']
                    path.parent.mkdir(parents=True,exist_ok=True)
                    if not rv.complete_png(path):
                        temp = path.with_suffix('.pending.png')
                        scene.render.filepath = str(temp)
                        assert 'FINISHED' in bpy.ops.render.render(write_still=True) and rv.complete_png(temp)
                        temp.replace(path)
                    report[path.relative_to(STUDY).as_posix()] = digest(path)
        print(split,furniture,len(report),flush=True)
    write(STUDY/f'{split}.json',dict(rows=rows, images=report, wall_palette=WALLS[split]))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('splits',nargs='+',choices=tuple(WALLS))
    for split in parser.parse_args(sys.argv[sys.argv.index('--')+1:]).splits:
        render(split)
