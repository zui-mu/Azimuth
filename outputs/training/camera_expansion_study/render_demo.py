"""Matched reference/curriculum/direct heldout-camera demonstration."""
import json
from pathlib import Path
import sys
import bpy
import numpy as np

stage=Path(__file__).resolve().parent
project=Path('E:/Coding/personal/Azimuth')
run=stage/'results'
sys.path.insert(0,str(project/'code/blender'))
from export_scene import add_human,chair_signature,frame_viewport,load_mesh,place_camera,verify_saved_scene
from render_views import configure
plan=json.loads((stage/'camera_plan.json').read_text())
manifest=json.loads((project/'data/training/multiview_poses_v1/manifest.json').read_text())
pose=plan['demo']['pose_id']
meshes={'reference':load_mesh(project/manifest['pose_files'][pose]['geometry'])}
for name in ('curriculum','direct'):meshes[name]=load_mesh(run/'demo'/name/'mesh.npz')
assert all(np.array_equal(pair[1],meshes['reference'][1]) for pair in meshes.values())
bpy.ops.wm.open_mainfile(filepath=str(project/'model/chair.blend'))
chair=chair_signature()
bounds=np.concatenate([pair[0] for pair in meshes.values()]+list(chair.values()))
proof=[]
for name,(vertices,faces) in meshes.items():
    bpy.ops.wm.open_mainfile(filepath=str(project/'model/chair.blend'))
    scene=bpy.context.scene;configure(scene,'BLENDER_EEVEE',32)
    scene.render.resolution_x=scene.render.resolution_y=512
    add_human(scene,vertices,faces)
    for view,direction in [('front',(1.,4.,1.2)),('side',(4.,.1,.7))]:
        place_camera(scene,bounds,direction)
        bpy.context.view_layer.update()
        scene.render.filepath=str(run/'demo'/f'{name}_{view}.png')
        assert 'FINISHED' in bpy.ops.render.render(write_still=True)
    if name=='reference':continue
    center=place_camera(scene,bounds,(2.6,4.,1.4));frame_viewport(scene,center)
    scene['source']='Known training pose reconstructed from heldout camera photos'
    scene['variant']=name;scene['pose_id']=pose
    scene.render.filepath=f'//../{name}_front.png'
    bpy.context.preferences.filepaths.save_version=0
    output=run/'demo'/name/'scene.blend'
    bpy.ops.wm.save_as_mainfile(filepath=str(output))
    delta=verify_saved_scene(output,chair,vertices,faces)
    proof.append({'variant':name,'max_vertex_difference_m':delta,'chair_preserved':True})
(run/'demo/blender_verification.json').write_text(json.dumps(proof,indent=2)+'\n')
print('VERIFIED',json.dumps(proof),flush=True)
