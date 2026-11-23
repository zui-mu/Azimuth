"""Render matched appearance changes while preserving the reference meshes and cameras."""
from hashlib import sha256
from itertools import product
from pathlib import Path
import sys

import bpy
import numpy as np

HERE = Path(__file__).resolve().parent
PRIOR = HERE.with_name('foot_contact_study')
sys.path.insert(0, str(HERE.with_name('multifurniture_study')))
import render_cases as old
from furniture import geometry, read, write

STYLES = ('base', 'wall_warm', 'wall_cool', 'light_low', 'light_high', 'prop_planter', 'prop_storage')
CASES = {
    'bench': ('01_base', '01_reach', '02_reach', '03_reach', '01_combined', '02_combined'),
    'bed': ('03_base', '01_reach', '02_reach', '03_reach', '01_combined', '02_combined'),
}


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def capture_dir(condition, row):
    return HERE/'captures'/condition/row['id']/'views'


def project(vertices, record):
    xcam = vertices@np.asarray(record['R']).T + np.asarray(record['t'])
    pixels = xcam@np.asarray(record['K']).T
    return pixels[:,:2]/pixels[:,2:], xcam[:,2]


def prop_placements(records, vertices, floor):
    """Keep decor outside or strictly behind each camera's actor bounds."""
    results = {}
    actor_bounds = []
    for record in records:
        uv,depth = project(vertices,record)
        actor_bounds.append((uv.min(0)-4.,uv.max(0)+4.,float(depth.max())))
    for direction in (-1,1):
        available = []
        for x,y in product((.85,1.05,1.26,1.47,1.70,1.90),(-.70,-.95,-1.20,-1.48,-1.78)):
            x *= direction
            bounds = np.array(list(product((x-.18,x+.18),(y-.17,y+.17),(floor,floor+.47))))
            visible = []
            for (lo,hi,behind),record in zip(actor_bounds,records,strict=True):
                uv,depth = project(bounds,record)
                if depth.min()<=.1:
                    break
                minimum,maximum = uv.min(0),uv.max(0)
                screen_lo = np.maximum(minimum,0.)
                screen_hi = np.minimum(maximum,[512.,384.])
                intersection = np.maximum(screen_hi-screen_lo,0.)
                overlaps = np.all(np.minimum(hi,screen_hi)>np.maximum(lo,screen_lo))
                if overlaps and depth.min()<=behind+.03:
                    break
                visible.append(bool(not overlaps and intersection[0]>=13 and intersection[1]>=15))
            if len(visible)==3 and any(visible):
                available.append((sum(visible),-abs(x)-.45*abs(y),x,y,visible))
        if not available:
            raise ValueError('No separate background prop fits these cameras')
        _,_,x,y,visible = max(available)
        results[direction] = ((x,y),visible)
    return results


def material(obj, name, shade):
    mat = old.scene_tools.new_material(name)
    old.base.set_material(mat,[*shade,.72])
    obj.data.materials.append(mat)


def make_props(placements, floor):
    features = {'prop_planter': [], 'prop_storage': []}
    for (x,y),_ in placements.values():
        bpy.ops.mesh.primitive_cone_add(vertices=24, radius1=.10, radius2=.16, depth=.24,
                                       location=(x,y,floor+.12))
        pot = bpy.context.object
        pot.name = 'Background planter'
        material(pot,'Planter terracotta',(.47,.125,.05))
        bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=2,radius=.13,location=(x,y,floor+.34))
        plant = bpy.context.object
        plant.name = 'Background foliage'
        plant.scale = (1.15,1.,.90)
        material(plant,'Planter foliage',(.065,.27,.115))
        features['prop_planter'].extend((pot,plant))
        for label,z,width,depth,thick,color in (
            ('Box',.14,.33,.31,.28,(.16,.29,.52)),('Lid',.295,.36,.34,.037,(.32,.46,.67))
        ):
            bpy.ops.mesh.primitive_cube_add(size=1.,location=(x,y,floor+z))
            box = bpy.context.object
            box.name = f'Background storage {label}'
            box.scale = (width,depth,thick)
            material(box,box.name,color)
            features['prop_storage'].append(box)
    return features


def set_condition(actor, setup, props, condition):
    old.scene_tools.apply_style(actor,setup,'plain',old.scene_tools.PALETTES['test'][0],0)
    for label,objects in props.items():
        for obj in objects:
            obj.hide_render = label!=condition
    if condition.startswith('wall_'):
        # Only the rear wall itself changes. Keep the accent pieces hidden.
        wall,mat = setup[3][0]
        wall.location.y = -2.15
        color = (.64,.46,.29) if condition=='wall_warm' else (.095,.18,.31)
        old.base.set_material(mat,[*color,.82])
        wall.hide_render = False
    if condition.startswith('light_'):
        strongest = max(setup[4],key=lambda light:light.data.energy)
        strongest.data.energy *= .4 if condition=='light_low' else 1.65
    bpy.context.view_layer.update()


def main():
    all_rows = {x['id']:x for x in read(PRIOR/'references/fresh.json')['examples']}
    selected = [all_rows[f'{kind}_fresh_{suffix}'] for kind,suffixes in CASES.items() for suffix in suffixes]
    images, rigs, reference_stamps, prop_layout = {},{},{},{}
    projection = 0.
    for name in CASES:
        asset_id = f'{name}_fresh'
        asset = geometry(PRIOR/'furniture'/asset_id)
        rows = [row for row in selected if row['furniture']==asset_id]
        scene,_ = old.new_scene(asset)
        camera = scene.camera
        rv = old.render_views
        rv.WIDTH,rv.HEIGHT = 512,384
        rv.configure(scene,'BLENDER_EEVEE',8)
        camera.data.type, camera.data.sensor_fit, camera.data.sensor_width = 'PERSP','HORIZONTAL',36.
        camera.data.clip_start = .03
        cache = {}
        for row in rows:
            path = PRIOR/'references/cases'/row['id']/'reference/mesh.npz'
            checksum = digest(path)
            if checksum!=row['reference_sha256']['mesh.npz']:
                raise ValueError(f'Changed original reference {path}')
            reference_stamps[row['id']] = checksum
            with np.load(path,allow_pickle=False) as mesh:
                cache[row['id']] = (mesh['vertices'],mesh['joints_m'],mesh['faces'])
        first,_,faces = cache[rows[0]['id']]
        actor = old.base.add_human(scene,first,faces)
        setup = old.scene_tools.full_style(scene,actor,faces)
        views = PRIOR/'captures/plain/cases'/rows[0]['id']/'views'
        records = read(views/'cameras.json')
        shifts = prop_placements(records,np.concatenate([x[0] for x in cache.values()]),asset['floor_z'])
        props = make_props(shifts,asset['floor_z'])
        prop_layout[name] = shifts
        rigs[name] = records
        for row in rows:
            source = PRIOR/'captures/plain/cases'/row['id']/'views'
            assert read(source/'cameras.json')==records
            vertices,joints,topology = cache[row['id']]
            assert np.array_equal(topology,faces)
            actor.data.vertices.foreach_set('co',vertices.ravel())
            actor.data.update()
            for condition in STYLES:
                folder = capture_dir(condition,row)
                write(folder/'cameras.json',records)
                write(folder/'registration.json',read(source/'registration.json'))
                set_condition(actor,setup,props,condition)
                for record in records:
                    assert rv.apply_camera(camera,record['capture'])==record
                    check = rv.check_projection(scene,camera,record,np.vstack((joints,vertices[::45])))
                    assert check['joint_in_frame_count']==55, row['id']
                    projection = max(projection,check['projection_max_px'])
                    file = folder/record['image']
                    file.parent.mkdir(parents=True,exist_ok=True)
                    if not rv.complete_png(file):
                        temp = file.with_suffix('.pending.png')
                        scene.render.filepath = str(temp)
                        assert 'FINISHED' in bpy.ops.render.render(write_still=True) and rv.complete_png(temp)
                        temp.replace(file)
                    images[file.relative_to(HERE).as_posix()] = digest(file)
            print('capture complete',row['id'],len(images),flush=True)
    write(HERE/'references.json',dict(examples=selected))
    write(HERE/'captures/manifest.json', dict(inputs=len(selected)*len(STYLES),images=images,rigs=rigs,
          reference_sha256=reference_stamps, prop_layout=prop_layout, projection_error_px=projection))


if __name__=='__main__':
    main()
