"""Render all four frozen methods and reference with identical review cameras."""
import json
from pathlib import Path
import sys
import bpy
import numpy as np

stage=Path(__file__).resolve().parent
project=Path('E:/Coding/personal/Azimuth')
results=stage/'results'
assert (results/'assessment/summary.json').is_file()
sys.path.insert(0,str(project/'code/blender'))
from export_scene import add_human,chair_signature,frame_viewport,load_mesh,place_camera,verify_saved_scene
from render_views import configure
plan=json.loads((stage/'camera_plan.json').read_text())
manifest=json.loads((project/'data/training/multiview_poses_v1/manifest.json').read_text())
pose=plan['demo']['pose_id']
assert plan['demo']['camera_ids']==plan['assessment']['triplets'][0]
case=results/'assessment'/f'{pose}__00'
meshes={'reference':load_mesh(project/manifest['pose_files'][pose]['geometry'])}
for name in ('raw','image_only','collision','contact'):
    meshes[name]=load_mesh(case/name/'mesh.npz')
assert all(np.array_equal(pair[1],meshes['reference'][1]) for pair in meshes.values())
bpy.ops.wm.open_mainfile(filepath=str(project/'model/chair.blend'))
chair=chair_signature()
bounds=np.concatenate([pair[0] for pair in meshes.values()]+list(chair.values()))
proof=[]
demo=results/'demo';demo.mkdir(exist_ok=True)
for name,(vertices,faces) in meshes.items():
    bpy.ops.wm.open_mainfile(filepath=str(project/'model/chair.blend'))
    scene=bpy.context.scene;configure(scene,'BLENDER_EEVEE',32)
    scene.render.resolution_x=scene.render.resolution_y=512
    add_human(scene,vertices,faces)
    for view,direction in [('front',(1.,4.,1.2)),('side',(4.,.1,.7))]:
        place_camera(scene,bounds,direction);bpy.context.view_layer.update()
        scene.render.filepath=str(demo/f'{name}_{view}.png')
        assert 'FINISHED' in bpy.ops.render.render(write_still=True)
    center=place_camera(scene,bounds,(2.6,4.,1.4));frame_viewport(scene,center)
    scene['source']='Frozen learned initializer; calibrated RGB refinement comparison'
    scene['variant']=name;scene['pose_id']=pose
    scene['warning']='Experimental result; not guaranteed correct or collision-free'
    scene.render.filepath=f'//{name}_front.png'
    bpy.context.preferences.filepaths.save_version=0
    output=demo/f'{name}.blend'
    bpy.ops.wm.save_as_mainfile(filepath=str(output))
    delta=verify_saved_scene(output,chair,vertices,faces)
    proof.append({'variant':name,'max_vertex_difference_m':delta,'chair_preserved':True,
                  'vertices':len(vertices),'faces':len(faces)})
(demo/'blender_verification.json').write_text(json.dumps(proof,indent=2)+'\n')
print('VERIFIED',json.dumps(proof),flush=True)
