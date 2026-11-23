"""Create one rotatable Blender scene for the reference and three direct outputs."""
from math import pi
from pathlib import Path
import sys

import bpy
import numpy as np
from mathutils import Vector

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.with_name('multifurniture_study')))
import render_cases as renderer
from export_scene import mesh_vertices_world
from furniture import geometry,read


def comparison(name,case):
    destination=HERE/'demo'/name
    asset=geometry(HERE/'furniture'/case['asset'])
    scene,furniture=renderer.new_scene(asset)
    scene.render.resolution_x,scene.render.resolution_y=1280,540
    parts=list(furniture.objects)
    originals=[mesh_vertices_world(obj).copy() for obj in parts]
    reference=HERE/'references/cases'/case['id']/'reference/mesh.npz'
    expected={}
    for index,(label,path,color) in enumerate((
        ('Reference',reference,(.68,.68,.69)),('A',destination/'A/mesh.npz',(.46,.60,.71)),
        ('B',destination/'B/mesh.npz',(.77,.53,.35)),('C',destination/'C/mesh.npz',(.43,.68,.52))
    )):
        offset=Vector(((1.5-index)*1.60,0.,0.))
        layer=bpy.data.collections.new(label)
        scene.collection.children.link(layer)
        for part,vertices in zip(parts,originals,strict=True):
            copied=part.copy()
            layer.objects.link(copied)
            copied.location+=offset
            expected[copied.name]=vertices+np.asarray(offset)
        vertices,faces=renderer.base.load_mesh(path)
        obj=renderer.base.add_human(scene,vertices,faces)
        obj.name=f'{label} SMPL-X'
        for collection in list(obj.users_collection):
            collection.objects.unlink(obj)
        layer.objects.link(obj)
        obj.location=offset
        renderer.base.set_material(obj.data.materials[0],[*color,.66])
        expected[obj.name]=vertices+np.asarray(offset)
        bpy.ops.object.text_add(location=(offset.x,.83,asset['floor_z']+1.09),rotation=(pi/2,0.,pi))
        mark=bpy.context.object
        mark.name=f'{label} label'
        mark.data.body=label
        mark.data.align_x='CENTER'
        mark.data.size=.10
    for part in parts:
        furniture.objects.unlink(part)
    center=renderer.place_camera(scene,np.vstack(list(expected.values())),(0.,6.8,2.2))
    renderer.frame_viewport(scene,center)
    path=destination/'comparison.blend'
    bpy.context.preferences.filepaths.save_version=0
    bpy.ops.wm.save_as_mainfile(filepath=str(path))
    bpy.ops.wm.open_mainfile(filepath=str(path))
    for key,vertices in expected.items():
        np.testing.assert_allclose(mesh_vertices_world(bpy.data.objects[key]),vertices,atol=3e-7,rtol=0.)
    print('reopened comparison',name,len(expected),flush=True)


if __name__=='__main__':
    for name,case in read(HERE/'demo/choices.json').items():
        comparison(name,case)
