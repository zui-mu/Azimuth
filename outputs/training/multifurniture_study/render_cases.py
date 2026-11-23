"""Render calibrated furniture cases and save a rotatable reconstructed scene."""
import argparse
from hashlib import sha256
from math import cos, radians, sin
from pathlib import Path
import sys

import bpy
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
from furniture import HERE, PROJECT, SIZES, geometry, parts_mesh, read, write

sys.dont_write_bytecode = True
sys.path.insert(0,str(HERE.with_name('direct_arm_pose_study')))
from render_direct_arm import base, render_views, scene_tools
from export_scene import frame_viewport, place_camera

RIGS = {
    'train': ((-67,14,2.90,29.8,-.4),(-42,21,2.83,30.3,.3),(-16,10,2.78,30,0),
              (14,18,2.84,30.5,-.3),(40,11,2.89,30,.5),(67,20,2.96,30,-.2)),
    'val': ((-56,19,2.94,30,.2),(4,15,2.80,29.8,-.3),(57,12,2.93,30.5,.4)),
    'test': ((-49,11,2.85,31,.4),(-6,23,2.91,30.4,-.4),(64,17,2.94,30.2,.25)),
}
COLORS = {'wood':(.30,.19,.104,.53),'frame':(.16,.19,.22,.64),'mattress':(.54,.62,.66,.75)}


def new_scene(asset):
    bpy.ops.wm.open_mainfile(filepath=str(PROJECT/'model/chair.blend'))
    scene = bpy.context.scene
    collection = bpy.data.collections.get('Chair')
    if collection is None:
        raise ValueError('Expected the original Chair collection')
    collection.hide_render = True
    collection.hide_viewport = True
    scene.objects['Preview ground'].location.z += asset['floor_z']+.45
    geometry_collection = bpy.data.collections.new('Registered furniture')
    scene.collection.children.link(geometry_collection)
    for part in asset['collision_boxes']:
        verts,faces = parts_mesh([part])
        mesh = bpy.data.meshes.new(part['name'])
        mesh.from_pydata(verts,[],faces)
        mesh.update()
        obj = bpy.data.objects.new(part['name'],mesh)
        geometry_collection.objects.link(obj)
        material = scene_tools.new_material(part['name'])
        base.set_material(material,COLORS[part['material']])
        mesh.materials.append(material)
    return scene,geometry_collection


def specs(split):
    target = [0.,.13,.30]
    for index,(yaw,elevation,radius,lens,roll) in enumerate(RIGS[split],1):
        az,el = radians(yaw),radians(elevation)
        offset = (radius*cos(el)*sin(az),radius*cos(el)*cos(az),radius*sin(el))
        yield dict(id=f'multifurniture_{split}_{index:02d}',target=target,
            location=[x+y for x,y in zip(target,offset,strict=True)],lens_mm=lens,roll_deg=roll)


def render(phase, smoke):
    manifest = HERE/'references'/f'{phase}.json'
    rows = read(manifest)['examples']
    hashes,rigs = {},{}
    largest_error = 0.
    for ordinal,name in enumerate(SIZES):
        items = [row for row in rows if row['furniture']==name]
        if not items or (smoke and name not in ('bench_train_low','bed_train_low')):
            continue
        asset = geometry(HERE/'furniture'/name)
        scene,_ = new_scene(asset)
        render_views.WIDTH,render_views.HEIGHT = 256,192
        render_views.configure(scene,'BLENDER_EEVEE',8)
        camera = scene.camera
        camera.data.type = 'PERSP'
        camera.data.sensor_fit = 'HORIZONTAL'
        camera.data.sensor_width = 36.
        camera.data.clip_start = .03
        rig = list(specs(phase))
        cameras = [render_views.apply_camera(camera,spec) for spec in rig]
        rigs[name] = cameras
        initial_mesh = HERE/'references/cases'/items[0]['id']/'reference/mesh.npz'
        vertices,faces = base.load_mesh(initial_mesh)
        actor = base.add_human(scene,vertices,faces)
        appearance = scene_tools.full_style(scene,actor,faces)
        for index,row in enumerate(items[:1] if smoke else items):
            file = HERE/'references/cases'/row['id']/'reference/mesh.npz'
            if sha256(file.read_bytes()).hexdigest()!=row['reference_sha256']['mesh.npz']:
                raise ValueError(f'Changed source mesh: {file}')
            with np.load(file,allow_pickle=False) as mesh:
                if not np.array_equal(mesh['faces'],faces):
                    raise ValueError(f'Changed topology: {file}')
                vertices = mesh['vertices']
                joints = mesh['joints_m']
            actor.data.vertices.foreach_set('co',vertices.ravel())
            actor.data.update()
            for look in ('plain','varied'):
                palettes = scene_tools.PALETTES[phase]
                group = index//5+ordinal
                scene_tools.apply_style(actor,appearance,look,palettes[group%len(palettes)],group)
                folder = HERE/'captures'/look/'cases'/row['id']/'views'
                write(folder/'cameras.json',cameras)
                write(folder/'registration.json',dict(furniture=name,world_from_furniture=np.eye(4).tolist()))
                for record,spec in zip(cameras,rig,strict=True):
                    actual = render_views.apply_camera(camera,spec)
                    if actual != record:
                        raise ValueError('Changed camera with the same identifier')
                    checks = render_views.check_projection(scene,camera,record,np.vstack((joints,vertices[::50])))
                    if checks['joint_in_frame_count']!=55:
                        raise ValueError(f'Image crop affected reference {row["id"]}')
                    largest_error = max(largest_error,checks['projection_max_px'])
                    image = folder/record['image']
                    image.parent.mkdir(parents=True,exist_ok=True)
                    if not render_views.complete_png(image):
                        pending = image.with_suffix('.tmp.png')
                        scene.render.filepath = str(pending)
                        if 'FINISHED' not in bpy.ops.render.render(write_still=True) or not render_views.complete_png(pending):
                            raise RuntimeError(f'Failed render: {image}')
                        pending.replace(image)
                    hashes[image.relative_to(HERE).as_posix()] = sha256(image.read_bytes()).hexdigest()
        print('captured',phase,name,len(hashes),flush=True)
    report = HERE/'captures'/f'{phase}_{"smoke" if smoke else "full"}.json'
    write(report,dict(images=hashes,projection_max_px=largest_error,manifest_sha256=sha256(manifest.read_bytes()).hexdigest(),rigs=rigs))


def export_demo(mesh_path, furniture_path, output):
    from export_scene import mesh_vertices_world

    asset = geometry(furniture_path)
    scene,collection = new_scene(asset)
    vertices,faces = base.load_mesh(mesh_path)
    actor = base.add_human(scene,vertices,faces)
    furniture = np.concatenate([mesh_vertices_world(obj) for obj in collection.objects])
    center = place_camera(scene,np.vstack((vertices,furniture)),(3.1,3.9,1.8))
    frame_viewport(scene,center)
    output.parent.mkdir(parents=True,exist_ok=True)
    bpy.context.preferences.filepaths.save_version = 0
    bpy.ops.wm.save_as_mainfile(filepath=str(output))
    actor_name = actor.name
    bpy.ops.wm.open_mainfile(filepath=str(output))
    loaded = bpy.data.objects[actor_name]
    np.testing.assert_allclose(mesh_vertices_world(loaded),vertices,atol=1e-7,rtol=0.)
    parts = bpy.data.collections['Registered furniture'].objects
    np.testing.assert_allclose(np.concatenate([mesh_vertices_world(obj) for obj in parts]),furniture,atol=1e-7,rtol=0.)
    print('verified Blender scene',str(output),'body vertices',len(vertices),'furniture parts',len(parts),flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=(*RIGS,'all','export'))
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--mesh',type=Path)
    parser.add_argument('--furniture',type=Path)
    parser.add_argument('--output',type=Path)
    args = parser.parse_args(sys.argv[sys.argv.index('--')+1:])
    if args.phase=='export':
        export_demo(args.mesh,args.furniture,args.output)
    else:
        for phase in RIGS if args.phase=='all' else (args.phase,):
            render(phase,args.smoke)
