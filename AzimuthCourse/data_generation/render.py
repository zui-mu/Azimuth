"""Blender-only renderer. Read geometry and calibrated cameras, never detector results."""
import bpy,sys,time,json,hashlib
from pathlib import Path
from mathutils import Matrix
import numpy as np

R,queue=map(Path,sys.argv[sys.argv.index('--')+1:])
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
read=lambda p:json.loads(p.read_bytes())
bpy.ops.wm.read_factory_settings(use_empty=True)
s=bpy.context.scene
s.render.engine='BLENDER_WORKBENCH'
s.render.resolution_percentage=100
s.render.resolution_x,s.render.resolution_y=512,384
s.render.image_settings.color_mode='RGB'
s.display.shading.color_type='OBJECT'
s.display.shading.light='STUDIO'
s.display.render_aa='FXAA'
s.world=bpy.data.worlds.new('neutral')
s.world.color=(.055,)*3
cam=bpy.data.objects.new('registered',bpy.data.cameras.new('camera'))
s.collection.objects.link(cam)
s.camera=cam
cam.data.sensor_fit='HORIZONTAL'
cam.data.sensor_width=36

def obj(v,f,c,smooth=False):
    m=bpy.data.meshes.new('model')
    m.from_pydata(v.tolist(),[],f.tolist())
    if smooth: m.polygons.foreach_set('use_smooth',np.ones(len(f),bool))
    o=bpy.data.objects.new('model',m)
    o.color=(*c,1)
    s.collection.objects.link(o)
    return o

for task in read(queue):
    start=time.monotonic()
    dest=R/task['views']
    receipt=dest/'render.json'
    if receipt.exists():
        done=read(receipt)
        assert done['task']==task and all(sha(dest/k)==h for k,h in done['images'].items())
        continue
    (dest/'images').mkdir(parents=True,exist_ok=True)
    skin,wood,ev=task['style']
    s.view_settings.exposure=ev
    with np.load(R/task['mesh']) as mesh:
        v=mesh['vertices']
        actor=obj(v,mesh['faces'],skin,True)
    lines=(R/task['obj']).read_text().splitlines()
    cv=np.array([line.split()[1:4] for line in lines if line.startswith('v ')],float)
    cf=np.array([[int(i.split('/')[0])-1 for i in line.split()[1:]] for line in lines if line.startswith('f ')])
    chair=obj(cv,cf,wood)
    qc=[]
    images={}
    for c in read(dest/'cameras.json'):
        cam.data.lens=c['K'][0][0]*36/512
        ext=np.eye(4)
        ext[:3]=np.c_[c['R'],c['t']]
        cam.matrix_world=Matrix(np.linalg.inv(ext)@np.diag([1,-1,-1,1]))
        bpy.context.view_layer.update()
        xyz=np.c_[np.vstack((v,cv)),np.ones(len(v)+len(cv))]
        p=xyz@ext[:3].T@np.array(c['K']).T
        uv=p[:,:2]/p[:,2:]
        ndc=xyz@np.asarray(cam.matrix_world.inverted()).T@np.asarray(cam.calc_matrix_camera(bpy.context.evaluated_depsgraph_get(),x=512,y=384)).T
        err=np.max(abs((ndc[:,:2]/ndc[:,3:])*[256,-192]+[256,192]-uv))
        margin=np.minimum(uv,[512,384]-uv)
        qc.append([float(err),float(margin[:len(v)].min()),float(margin[len(v):].min())])
        assert p[:,2].min()>0 and err<.001 and margin[:len(v)].min()>0,qc
        s.render.filepath=str(dest/c['image'])
        bpy.ops.render.render(write_still=True)
        images[c['image']]=sha(dest/c['image'])
    receipt.write_text(json.dumps(dict(task=task,images=images,qc=qc,seconds=time.monotonic()-start)))
    for o in [actor,chair]:
        m=o.data
        bpy.data.objects.remove(o,do_unlink=True)
        bpy.data.meshes.remove(m)
