"""Use the existing authoring rig, Blender worker and fresh independent readers."""
from pathlib import Path
import numpy as np
import igl
from ..presentation.blender_export import _run_worker,EDITABLE_BONES,EDIT_SPECS,find_blender
from .pipeline import read,save,digest,course_root,assets,NATIVE_AXIS

def export(run,root,out,executable=None):
    blender=find_blender(executable)
    state=read(run/'run.json')
    job=state['input'];off=np.array(state['registration'])
    template=assets(root,False)['SMPLX_NEUTRAL.npz']
    entry=next(r for r in read(course_root()/'configs/assets_manifest.json')['assets'].values() if r['course_path'].endswith('authoring_rig.blend'))
    override=read(root/'asset_manifest.json') if (root/'asset_manifest.json').exists() else {}
    rig=root/override.get('authoring_rig.blend',entry['course_path'])
    if digest(rig)!=entry['sha256'] or digest(Path(job['cad']))!=job['cad_sha256']:raise ValueError('rig or CAD identity')
    out.mkdir(exist_ok=False,parents=True)
    arrays={}
    for src,tag in [('initial_pose','v1'),('T7','refined')]:
        g=np.load(run/'reconstruction'/(src+'.npz'))
        arrays.update({tag+'_pose':g['q'],tag+'_translation':g['t']-NATIVE_AXIS.T@off,tag+'_vertices':g['vertices']-off,
                       tag+'_joints':g['joints']-off,'faces':g['faces']})
    save(out/'result.npz',arrays)
    v,f=igl.read_triangle_mesh(job['cad']);v-=off
    cad=out/'registered.obj'
    with cad.open('w') as file:
        for p in v:file.write('v %.12g %.12g %.12g\n'%tuple(p))
        for face in f:file.write('f %d %d %d\n'%tuple(face+1))
    cams=[];checks={}
    for raw in job['cameras']:
        t=np.array(raw['t'])+np.array(raw['R'])@off
        cams.append(dict(raw,t=t.tolist()))
        checks[raw['id']]=[]
        for p in arrays['refined_joints']:
            h=np.array(raw['K'])@(np.array(raw['R'])@p+t)
            checks[raw['id']].append([p.tolist(),(h[:2]/h[2]).tolist()])
    cfg=dict(source_rig=str(rig),template=str(template),source_rig_sha256=digest(rig),template_sha256=digest(template),
        result_npz=str(out/'result.npz'),furniture_obj=str(cad),furniture_obj_sha256=digest(cad),furniture={'floor_z':job['floor_z_m']},
        cameras=cams,expected_projections=checks,editable_bones=list(EDITABLE_BONES),output_dir=str(out))
    def worker(name,c):
        rec=_run_worker(blender,name,c,out,name)
        if rec['exit_code']:raise RuntimeError(rec)
    worker('export_scene',cfg)
    blend=out/'interaction.blend'
    req=dict(blend=str(blend),blend_sha256=digest(blend))
    worker('verify_scene',req)
    worker('edit_scene',dict(req,edits=list(EDIT_SPECS),render_edit_preview=False))
    rb=np.load(out/'readback_geometry.npz')
    diff=lambda a,b:np.linalg.norm(a-b,axis=1).max()*1000
    err={a+'_'+k:diff(rb[a+'_'+k],arrays[b+'_'+k]) for a,b in [('initial','v1'),('refined','refined')] for k in ['joints','vertices']}
    err.update(cad=diff(rb['furniture_vertices'],v),floor=abs(rb['floor_z'][0]-job['floor_z_m'])*1000)
    ed=np.load(out/'edit_geometry.npz');mov={}
    for spec in EDIT_SPECS:
        n=spec['name']
        orig=ed[n+'_before_vertices']
        mov[n]=diff(orig,ed[n+'_edited_vertices'])
        err[n]=diff(orig,ed[n+'_restored_vertices'])
        err[n+'_other']=diff(ed[n+'_other_before_vertices'],ed[n+'_other_after_vertices'])
        err[n+'_cad']=diff(ed[n+'_furniture_before'],ed[n+'_furniture_after'])
    projection=read(out/'camera_projection.json')
    status='PASS' if projection['passed'] and max(err.values())<1 and min(mov.values())>.01 and req['blend_sha256']==digest(blend) else 'FAIL'
    save(out/'verification.json',dict(status=status,errors_mm=err,movement_mm=mov,projection=projection,**req))
    if status!='PASS':raise ValueError('Blender readback failed')
    return status
