"""Matched diagnostic reference/prediction views and independently reopened scenes."""
import json
from pathlib import Path
import sys

import bpy
import numpy as np

stage = Path(__file__).resolve().parent
project = Path('E:/Coding/personal/Azimuth')
sys.path.insert(0, str(project / 'code/blender'))
from export_scene import add_human, chair_signature, frame_viewport, load_mesh, place_camera, verify_saved_scene
from render_views import configure

selection = json.loads((stage / 'selection.json').read_text())
manifest = json.loads((project / 'data/training/multiview_poses_v1/manifest.json').read_text())
report = []
for pose in selection['pose_ids']:
    bpy.ops.wm.open_mainfile(filepath=str(project / 'model/chair.blend'))
    scene = bpy.context.scene
    configure(scene, 'BLENDER_EEVEE', 32)
    scene.render.resolution_x = scene.render.resolution_y = 384
    chair = chair_signature()
    output = stage / 'fixed_camera/predictions' / pose
    reference, faces = load_mesh(project / manifest['pose_files'][pose]['geometry'])
    predicted, pf = load_mesh(stage / 'fixed_camera/public' / pose / 'prediction/mesh.npz')
    assert np.array_equal(faces, pf)
    actor = add_human(scene, reference, faces)
    bounds = np.concatenate([reference, predicted, *chair.values()])
    for variant, vertices in [('reference', reference), ('prediction', predicted)]:
        actor.data.vertices.foreach_set('co', vertices.ravel())
        actor.data.update()
        for view, direction in [('front', (1.,4.,1.2)), ('side',(4.,.1,.7))]:
            place_camera(scene, bounds, direction)
            bpy.context.view_layer.update()
            scene.render.filepath = str(output / f'{variant}_{view}.png')
            assert 'FINISHED' in bpy.ops.render.render(write_still=True)
    center = place_camera(scene, bounds, (2.6,4.,1.4))
    frame_viewport(scene, center)
    scene['source'] = 'Fixed-camera TRAIN sample memorization diagnostic, public RGB prediction'
    scene['pose_id'] = pose
    scene.render.filepath = '//prediction_front.png'
    bpy.context.preferences.filepaths.save_version = 0
    destination = output / 'scene.blend'
    bpy.ops.wm.save_as_mainfile(filepath=str(destination))
    delta = verify_saved_scene(destination, chair, predicted, faces)
    report.append({'pose_id': pose, 'max_vertex_difference_m': delta, 'chair_preserved': True,
                   'path': f'predictions/{pose}/scene.blend'})
(stage / 'fixed_camera/blender_verification.json').write_text(json.dumps(report, indent=2) + '\n')
print('VERIFIED', json.dumps(report), flush=True)
