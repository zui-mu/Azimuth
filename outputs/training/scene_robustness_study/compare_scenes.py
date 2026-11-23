"""Export side-by-side reconstructions and verify both meshes after reopening."""
from math import pi
from pathlib import Path
import sys

import bpy
import numpy as np
from mathutils import Vector

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.with_name('multifurniture_study')))
import render_cases as old
from export_scene import mesh_vertices_world
from furniture import geometry, read


def label(text,x,y,z,size):
    bpy.ops.object.text_add(location=(x,y,z), rotation=(pi/2,0.,pi))
    line=bpy.context.object
    line.name=f'Label {text}'
    line.data.body=text
    line.data.align_x='CENTER'
    line.data.size=size


def comparison(factor, item):
    destination = HERE/'demo'/factor
    asset_path = HERE.with_name('foot_contact_study')/'furniture'/item['furniture']
    asset = geometry(asset_path)
    scene, furniture = old.new_scene(asset)
    parts = list(furniture.objects)
    groups = []
    original = [mesh_vertices_world(obj).copy() for obj in parts]
    for offset,name,caption,shade in (
        (1.,'baseline','Baseline',(.63,.66,.70)),
        (-1.,'variation',item['condition'].replace('_',' '),(.32,.53,.70))
    ):
        group=bpy.data.collections.new(caption)
        scene.collection.children.link(group)
        added = []
        for part,vertices in zip(parts,original,strict=True):
            copy=part.copy()
            group.objects.link(copy)
            copy.location.x += offset
            added.append((copy,vertices+np.array([offset,0.,0.])))
        with np.load(destination/name/'mesh.npz',allow_pickle=False) as data:
            vertices,faces = data['vertices'],data['faces']
        person = old.base.add_human(scene,vertices,faces)
        person.name = f'{caption} SMPL-X'
        for collection in list(person.users_collection):
            collection.objects.unlink(person)
        group.objects.link(person)
        person.location=Vector((offset,0.,0.))
        old.base.set_material(person.data.materials[0],[*shade,.62])
        added.append((person,vertices+np.array([offset,0.,0.])))
        label(caption,offset,.65,asset['floor_z']+.99,.085)
        groups.extend(added)
    for part in parts:
        furniture.objects.unlink(part)
    coords=np.concatenate([verts for _,verts in groups])
    aim=old.place_camera(scene,coords,(0.,4.75,1.72))
    old.frame_viewport(scene,aim)
    output=destination/'comparison.blend'
    expected={obj.name:vertices for obj,vertices in groups}
    bpy.context.preferences.filepaths.save_version=0
    bpy.ops.wm.save_as_mainfile(filepath=str(output))
    bpy.ops.wm.open_mainfile(filepath=str(output))
    for name,vertices in expected.items():
        np.testing.assert_allclose(mesh_vertices_world(bpy.data.objects[name]),vertices,atol=2e-7,rtol=0.)
    print('reopened comparison',factor,len(expected),flush=True)


if __name__=='__main__':
    for name,pair in read(HERE/'demo/examples.json').items():
        comparison(name,pair)
