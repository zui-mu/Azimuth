"""General command. Every input is sensor data or an explicit asset binding."""
import argparse,json,time
from pathlib import Path
import cv2,igl,numpy as np,torch
from ..core.assets import digest,course_root
from ..prediction.unified._core.dwpose import DWPose
from .g1 import BodyModel,ObservationContract,POINT_NAMES,JOINT_IDS,NATIVE_AXIS
from . import cp2,optics,environment
from .consistency import reconstruct,joint
from .fitting import fit,predict
from .cad_exact import OriginalMesh

def read(p):
    return json.loads(Path(p).read_text(encoding='utf-8-sig'))

def save(p,data):
    p.parent.mkdir(exist_ok=True,parents=True)
    if p.suffix=='.npz':np.savez(p,**data)
    else:p.write_text(json.dumps(data,ensure_ascii=False,default=lambda x:x.tolist() if hasattr(x,'tolist') else str(x),allow_nan=False,indent=1),encoding='utf8')

def assets(root,calibrate):
    override=read(root/'asset_manifest.json') if (root/'asset_manifest.json').is_file() else {}
    paths={}
    for name,b in read(course_root()/'configs/general_assets.json').items():
        if not calibrate and name.endswith('.pt'):continue
        p=(root/override.get(name,b['course_path'])).resolve()
        if not p.is_file() or digest(p)!=b['sha256']:raise ValueError('Missing or invalid model '+name)
        paths[name]=p
    return paths

def prepare(case,use_empty):
    job=read(case/'job.json')
    if not use_empty:
        for f in ('empty_rgb','empty_sha256'):job.pop(f,None)
    off=np.asarray(job.get('world_from_furniture',np.eye(4)),float)
    if off.shape!=(4,4) or not np.isfinite(off).all() or not np.allclose(off[:3,:3],np.eye(3)) or not np.allclose(off[3],[0,0,0,1]):
        raise ValueError('Translation-only registration required')
    floor=float(job['floor_z_m'])+off[2,3]
    if not np.isfinite(floor):raise ValueError('floor')
    for key,sha in [('cad','cad_sha256'),('surfaces','surface_sha256'),('rgb','rgb_sha256'),('empty_rgb','empty_sha256')]:
        if key in ('surfaces','empty_rgb') and key not in job:continue
        multi=key.endswith('rgb')
        paths=[(case/p).resolve() for p in (job[key] if multi else [job[key]])]
        h=[digest(p) for p in paths]
        if multi and len(h)!=3 or sha in job and (h if multi else h[0])!=job[sha]:raise ValueError(key+' identity')
        job[key]=paths if multi else paths[0]
        job[sha]=h if multi else h[0]
    views=[optics.WorkView.create(c) for c in job['cameras']]
    if len(views)!=3 or len(set(x.work['id'] for x in views))!=3:raise ValueError('three different cameras')
    cams=[optics.camera_from_static_record(x.work) for x in views]
    if max(np.linalg.norm(a.R.T@a.t-b.R.T@b.t) for a in cams for b in cams)<1e-5:raise ValueError('no baseline')
    v,f=igl.read_triangle_mesh(str(job['cad']))
    meta=read(job['surfaces']) if 'surfaces' in job else {}
    ids=meta.get('oriented_flipped_indices',[])
    f[ids]=f[ids,::-1]
    cad=OriginalMesh(v,f)
    if meta and meta['mesh_sha256']!=cad.sha256:raise ValueError('CAD/surface mismatch')
    return job,off[:3,3],floor,views,cams,cad

def observe(job,views,cams,paths,output):
    det=DWPose(detector_path=paths['yolox_l.onnx'],pose_path=paths['dw-ll_ucoco_384.onnx'])
    uv=np.full((3,133,2),np.nan);cf=np.zeros((3,133));boxes=np.full((3,4),np.nan)
    imgs=[]
    for i,p in enumerate(job['rgb']):
        im=cv2.imdecode(np.fromfile(p,dtype=np.uint8),cv2.IMREAD_COLOR|cv2.IMREAD_IGNORE_ORIENTATION)
        if im is None or im.shape[:2]!=(views[i].native['height'],views[i].native['width']):raise ValueError('RGB camera mismatch')
        imgs.append(im[:,:,::-1])
        y=det.infer(im)
        if y is not None:uv[i],cf[i],boxes[i]=y
    valid=np.isfinite(uv).all(-1)&np.isfinite(cf)&(cf>=.3)
    cf=np.where(np.isfinite(cf),cf.clip(min=0),0)
    save(output/'detections.npz',dict(raw_keypoints=uv,raw_confidence=cf,raw_valid=valid,detector_boxes=boxes))
    work=np.array([v.pixels(row[5:17]) for v,row in zip(views,uv)])
    native=[optics.camera_from_static_record(v.native) for v in views]
    info=dict(uv_px=uv[:,5:17],work_uv=work,confidence=cf[:,5:17],valid=valid[:,5:17],joint_names=POINT_NAMES,joint_ids=JOINT_IDS,
        camera_ids=[c.id for c in cams],image_size=[[c.width,c.height] for c in native],**{'camera_'+k:[getattr(c,k) for c in native] for k in ('K','R','t')})
    save(output/'body12_raw.npz',info)
    return ObservationContract.identity(cams,work,cf[:,5:17].clip(0,1),valid[:,5:17]),imgs,int(np.isfinite(boxes[:,0]).sum())

def silhouette(job,views,raw,imgs,body,cad):
    masks={};quality={}
    for i,p in enumerate(job.get('empty_rgb',[])):
        bg=optics.rgb_array(p)
        if bg.shape!=imgs[i].shape:raise ValueError('background dimensions')
        mask=optics.visible_clay_mask(imgs[i],bg)
        v=views[i];key=raw.cameras[i].id
        quality[key]=optics.mask_quality(v,mask,raw.uv_px[i,raw.valid[i]])
        if quality[key]['included']:masks[key]=v.mask_to_work(mask)
    if not masks:return None,quality
    return optics.StaticSilhouetteFitter([c for c in raw.cameras if c.id in masks],masks,body.faces,(cad.vertices,cad.faces),views),quality

def score(g,common,own,cad,floor):
    c,_,d,_=common
    points=g['joints'][JOINT_IDS]
    e=[];loo=[]
    for v,cam in enumerate(c.cameras):
        for j in np.where(c.effective_valid()[v])[0]:
            distance=np.linalg.norm(cam.project(points[j])[0]-c.uv_px[v,j])
            e.append(min(45,distance))
            # Evaluate a pair's prediction in the held-out raw image. Keep the
            # same raw eligibility for both arms. Missing predictions pay the cap.
            mask=np.arange(3)!=v
            reference=joint(c,j,mask)['point_m']
            if reference is not None:
                trial=reference if own is common else joint(own[0],j,mask)['point_m']
                err=45.
                if trial is not None:
                    xy,depth=cam.project(trial)
                    if depth>0:err=min(45.,np.linalg.norm(xy-c.uv_px[v,j]))
                loo.append(err)
    valid=d['valid_3d']
    metric=np.linalg.norm(points[valid]-d['points_m'][valid],axis=1)
    z=g['vertices'][:,2].min()
    signed=igl.signed_distance(g['vertices'].astype(float),cad.vertices,cad.faces,igl.SignedDistanceType.SIGNED_DISTANCE_TYPE_PSEUDONORMAL)[0]
    coverage=max(0,int(valid.sum())-int(own[2]['valid_3d'].sum()))
    return dict(pixel=np.mean(e)/10,loo=np.mean(loo)/25 if loo else 0,
        metric=np.average(np.minimum(metric,.10),weights=d['reliability_3d'][valid])*12,
        bones=.24*np.nansum(np.clip(np.abs(own[2]['bone_residual'][:8])-.15,0,.6)),
        coverage_penalty=coverage*.34,limit=.15*len(environment.prior(g['q'])['violations']),
        pose=.01*np.sum(g['q'][1:22]**2),penetration=min(.5,max(0,floor-z)*3+max(0,-min(signed))*3))

def run(case,root,out,*,calibrate=True,contour=True,correct=True,ablate=False):
    start=time.perf_counter()
    torch.set_num_threads(1);cv2.setNumThreads(1)
    def log(message):print(message,round(time.perf_counter()-start,3),flush=True)
    out.mkdir(parents=True,exist_ok=False)
    obs=out/'observations';sk=out/'skeleton';rec=out/'reconstruction'
    job,off,floor,views,cams,cad=prepare(case,contour)
    paths=assets(root,calibrate)
    body=BodyModel(paths['SMPLX_NEUTRAL.npz']).eval().requires_grad_(False)
    log('YOLOX / DWPose')
    raw,imgs,n=observe(job,views,cams,paths,obs)
    td=time.perf_counter()-start
    log('Body12 / triangulation')
    def review(name,c,fix,protect=None):
        r=reconstruct(c,body,fix,protect,cad)
        save(sk/(name+'.npz'),r[2]);save(sk/(name+'.json'),r[3])
        return r
    plain=review('raw_triangulation',raw,False)
    base=review('corrected_triangulation',raw,True)
    save(obs/'observation_review.json',base[3])
    cp=None
    if calibrate:
        log('CP2')
        net=cp2.SharedCalibrator()
        net.load_state_dict(torch.load(paths['calibrator_cp2_final.pt'],map_location='cpu',weights_only=True))
        net.eval().requires_grad_(False)
        x,frames,_=cp2.runtime_features(raw,cad.vertices,cad.faces)
        with torch.no_grad():y=net(torch.tensor(x.reshape(-1,26),dtype=torch.float32)).numpy().reshape(3,12,3)
        up=cp2.apply_predictions(raw,frames,y)
        save(obs/'body12_calibrated.npz',dict(features=x,prediction=y,work_uv=up.uv_px,confidence=up.final_reliability,valid=up.valid,
            uv_px=[up.uv_px[i]/v.H.diagonal()[:2] for i,v in enumerate(views)]))
        cp=review('calibrated',up,True,raw)
    log('SMPL-X / root + full body')
    records={};hist={}
    def store(tag,g):
        records[tag]=g;save(rec/(tag+'.npz'),g)
        return g
    def solve(tag,r,full=True,metric=True,hip=False,fitter=None,warm=None):
        g,info,states=fit(body,r,full,metric,hip,fitter,warm)
        hist[tag]=info
        for kind,qt in states.items():
            if kind in ('initial','translation','H0','H1','H2','H3') or kind.startswith('contour'):
                save(rec/tag/(kind+'.npz'),predict(body,*qt))
        return store(tag,g)
    if ablate:
        solve('T0',plain,False,False)
        solve('T1',base,False,False)
        solve('T2',plain,True,False)
        solve('T3',plain,False,True)
        if cp:
            solve('C1',review('offset',cp2.apply_predictions(raw,frames,y,weight=False),True))
            solve('C2',review('reliability',up,True))
            solve('C3',cp)
    a=solve('T4',base)
    b=None;why='disabled'
    if cp:
        try:b=solve('C4',cp,hip=True)
        except ValueError as e:why=str(e)
    components={'raw':score(a,base,base,cad,floor)}
    pick=False
    if b:
        components['cp2']=score(b,base,cp,cad,floor)
        pick=sum(components['cp2'].values())+.03<sum(components['raw'].values())
        why=None if pick else 'insufficient_common_gain'
    store('T5',b if pick else a)
    plain_pick=pick
    log('contour / candidate selection')
    fitter,quality=silhouette(job,views,raw,imgs,body,cad)
    iou={}
    if fitter:
        for name,g,r in [('raw',a,base),('cp2',b,cp)]:
            if g is None:continue
            z=solve(name+'_contour',r,hip=name=='cp2',fitter=fitter,warm=(g['q'],g['t']))
            iou[name]=environment.lower._mean_iou(fitter,z['vertices'],640)
        pick=iou.get('cp2',-1)>iou['raw']+1e-6
        why=None if pick else 'raw_iou_preferred'
        store('T6',records['cp2_contour' if pick else 'raw_contour'])
    g=records['T6' if fitter else 'T5']
    review=cp if pick else base
    changed=int((raw.valid&(np.linalg.norm(up.uv_px-raw.uv_px,axis=-1)>1e-6)).sum()) if cp else 0
    receipt=dict(selected_branch='cp2' if pick else 'raw',scores_plain='cp2' if plain_pick else 'raw',
        raw_score=sum(components['raw'].values()),calibrated_score=sum(components['cp2'].values()) if b else None,
        score_components=components,support_count=review[2]['support_views'].sum(),coverage_penalty=components.get('cp2',{}).get('coverage_penalty'),
        model_forward_count=int(calibrate),calibrated_joint_count=changed,accepted_corrections=changed if pick else 0,
        fallback_reason=why,iou=iou,quality=quality,fit=hist)
    save(rec/'candidate_selection.json',receipt)
    from scipy.spatial.transform import Rotation
    branch='C4' if pick else 'T4'
    with np.load(rec/branch/'initial.npz') as state:
        init=dict(state)
    scores=hist[branch]['scores']
    ranked=sorted(scores.values())
    margin=(ranked[1]-ranked[0])/max(1.e-9,ranked[1]) if len(ranked)>1 else 0.
    axis=init['q'][0]
    save(rec/'root_initialization.json',dict(
        root_rotation_matrix=Rotation.from_rotvec(axis).as_matrix(),
        root_rotation_axis_angle=axis,translation_native_m=init['t']-NATIVE_AXIS.T@off,
        pelvis_furniture_m=init['joints'][0]-off,initial_pose_rad=init['q'],
        root_confidence=margin,confidence_kind='relative score gap, not a probability',
        candidate_scores=scores,selected=hist[branch]['root_selected'],
        fallback_reason='yaw_only' if len(scores)<2 else None))
    save(rec/'initial_pose.npz',init)
    save(rec/'fitted_pose.npz',g)
    save(rec/'fitted_mesh.npz',{k:g[k] for k in ['vertices','joints','faces']})
    log('geometry / local correction')
    ts=time.perf_counter()
    final,before,after,trace=environment.refine(body,cad,floor,g,review,fitter,correct)
    store('T7',final)
    for name,data in [('before',before),('after',after),('correction_trace',trace)]:save(out/'geometry'/(name+'.json'),data)
    q,t=final['q'],(final['t']-NATIVE_AXIS.T@off).astype(np.float32)
    geo=predict(body,q,t)
    assert np.max(np.abs(geo['vertices']-final['vertices']+off))<1e-5
    save(out/'final/pose.npz',dict(pose=q,translation=t,**geo))
    save(out/'final/mesh.npz',dict(vertices=geo['vertices'],faces=body.faces,joints=geo['joints']))
    save(out/'final/checks.json',after)
    px,mm=environment.visual(final,review)
    stat=dict(status='COMPLETE',certification='NOT_CERTIFIED',job_sha256=digest(case/'job.json'),input=job,asset_hash={k:digest(p) for k,p in paths.items()},
        registration=off,work=[x.receipt() for x in views],branch=receipt['selected_branch'],calibrator=calibrate,correct=correct,contour=bool(fitter),detected=n,
        n2=raw.valid.sum(),n3=review[2]['valid_3d'].sum(),pixel=px,residual_mm=mm,
        changed=not np.array_equal(final['vertices'],g['vertices']),geometry_s=time.perf_counter()-ts,detect_s=td,elapsed=time.perf_counter()-start,
        iterations=sum(x['iterations'] for z in hist.values() for x in z['history']),training=0)
    save(sk/'skeleton_quality.json',dict(recovered=stat['n3'],pixel=px,residual_mm=mm))
    save(out/'final/summary.json',stat);save(out/'run.json',stat)
    log('complete')
    return stat

def main(argv):
    p=argparse.ArgumentParser()
    p.add_argument('--pipeline',choices=['general'],required=True)
    for key in ['case','output','asset-root']:p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--calibrator',choices=['cp2','off'],default='cp2')
    for key in ['contour','geometry-correction']:p.add_argument('--'+key,choices=['auto','off'],default='auto')
    for key in ['save-stages','save-trace','ablate']:p.add_argument('--'+key,action='store_true')
    p.add_argument('--export-general',type=Path)
    p.add_argument('--blender',type=Path)
    a=p.parse_args(argv)
    path=a.output.resolve()
    allowed=[course_root()/'results',course_root().parent/'outputs']
    for par in course_root().parents:
        if (par/'AzimuthCourse').is_dir() or (par/'SPEC.md').exists() and (par/'architecture.md').exists():
            allowed.append(par/'outputs/experiments')
    if not any(path.is_relative_to(t.resolve()) for t in allowed):p.error('use a fresh run in project results')
    if a.export_general:
        from .export import export
        export(a.export_general.resolve(),a.asset_root.resolve(),path,a.blender)
        print('Blender PASS')
        return 0
    run(a.case.resolve(),a.asset_root.resolve(),path,calibrate=a.calibrator=='cp2',contour=a.contour=='auto',correct=a.geometry_correction=='auto',ablate=a.ablate)
    return 0
