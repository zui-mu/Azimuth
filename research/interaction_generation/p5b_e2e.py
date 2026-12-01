"""Run the fixed offline P5B paired image-to-interaction pilot."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import cv2
import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation

from .acceptance import StaticVerifier
from .batch_conditions import _raster, _rgb
from .body import ShapeBodyModel, save_shape_pose
from .boundary_funnel import analyze, decode
from .camera_registration import project
from .dual_track_evaluator import evaluate
from .geometry import OriginalMesh
from .image_cad_gate import gate
from .occlusion_limb_completer import complete_limb, route_conflicts
from .p0_benchmark import Inputs
from .p4_stage2_pilot import AUDIT, Case, _intent_readings, _load_scorer, _write
from .p4_stage21_pilot import configure_threads
from .p5_integration_pilot import _search
from .p5b_inputs import NEUTRAL, image_observation, load_scenes
from .p5b_route_a import COCO, aim_limb, body_seed, filtered, joints_only, limb_pairs, primary_observations, read_camera, retarget, triangulated
from .p5b_route_b import RouteB
from .semantic_dedup import PoseEntry, deduplicate
from .solver_core import sample_atlas


VERIFY = dict(allow_joint_folds=True, allow_intrinsic_toes=True, allow_thigh_contacts=True)
_WORKER = {}


def _actual_local_regions(scene, camera, detection):
    regions = [scene.region]
    if scene.spec.kind == 'seated' and detection is not None:
        points, confidence, _ = detection
        for side, wrist in (('left', 9), ('right', 10)):
            rail = f'{side}_armrest'
            if rail not in scene.cad.regions or confidence[wrist] < .30:
                continue
            patch = scene.cad.triangles[list(scene.cad.regions[rail])].reshape(-1, 3)
            uv, z = project(patch, camera)
            if np.all(z > .05):
                # Pixel bbox is only the association window, never the measured CAD boundary.
                distance = np.linalg.norm(np.maximum(0., np.maximum(uv.min(0)-points[wrist], points[wrist]-uv.max(0))))
                if distance <= 18.:
                    regions.append(rail)
    return regions


def grade_images(scene, raw, output):
    results = []
    for i, (camera, image) in enumerate(zip(scene.cameras, scene.images, strict=True)):
        original = np.array(Image.open(image).convert('RGB'))
        if original.shape[:2] != (camera['height'], camera['width']):
            results.append(dict(view_id=camera['id'], status='reject', reasons=['rgb_camera_size_mismatch']))
            continue
        detection = raw[camera['id']]
        source = 'archived_or_rendered_visibility'
        if scene.masks is None:
            source = 'rgb_wood_colour_and_person_grabcut'
            observed, occluded = image_observation(original, detection)
        else:
            observed, occluded = scene.masks[i]
        edges = cv2.Canny(cv2.cvtColor(original, cv2.COLOR_RGB2GRAY), 24, 63) > 0
        patches = _actual_local_regions(scene, camera, detection)
        metrics = []
        for region in patches:
            reply = gate(scene.cad.vertices, scene.cad.faces, camera, observed, occluded=occluded,
                         local_faces=scene.cad.regions[region], observed_edges=edges)
            visual = reply.pop('visualization')
            if not metrics:
                overlay = original.copy()
                overlay[visual['cad_silhouette']] = [35, 216, 224]
                overlay[visual['observed_silhouette']] = [250, 170, 40]
            overlay[visual['cad_local_edges']] = [193, 73, 214]
            overlay[visual['observed_local_edges']] = [252, 236, 104]
            metrics.append(dict(region=region, **reply))
        status = next((s for s in ('reject','uncertain') if any(m['status']==s for m in metrics)), 'pass')
        output_path = output/f"{camera['id']}-gate.png"
        Image.fromarray(overlay).save(output_path)
        results.append(dict(view_id=camera['id'], status=status, observation_provider=source,
                            regions=metrics, visualization=str(output_path)))
    status = next((s for s in ('reject','uncertain') if any(m['status']==s for m in results)), 'pass')
    return {'status':status,'views':results}


def detect(scene, detector):
    if scene.detections is not None:
        return scene.detections, 'sha_bound_wholebody_cache'
    found = {}
    for camera, path in zip(scene.cameras,scene.images,strict=True):
        arr = cv2.imdecode(np.frombuffer(path.read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
        found[camera['id']] = detector.infer(arr) if arr is not None else None
    return found, 'frozen_yolox_dwpose_onnx'


def _contact(site, surface, atlas, role='support', tier='mandatory_core'):
    return dict(body_part=site, surface=surface, role=role, tier=tier, samples=atlas[site].tolist())


def read_contacts(scene, source_body, q, t, image_points, routes):
    """Share one image-conditioned contact proposal across A/B within a case."""
    atlas = sample_atlas(source_body)
    kind = scene.spec.kind
    if kind == 'squat':
        return [_contact(f'{side}_sole',scene.region,atlas) for side in ('left','right')], []
    graph = [_contact(f'{side}_sole','ground',atlas,tier='conditional_secondary' if kind=='seated' else 'mandatory_core')
             for side in ('left','right')]
    if kind == 'standing_brace':
        graph += [_contact(f'{side}_palm',scene.region,atlas) for side in ('left','right')]
    if kind != 'seated':
        return graph, []
    graph.insert(0,_contact('pelvis',scene.region,atlas))
    if q is None:
        return graph, []
    vertices,joints = decode(source_body,q,t)
    inferred = []
    for i, side in enumerate(('left','right')):
        site,rail,thigh=f'{side}_palm',f'{side}_armrest',f'{side}_thigh'
        hit = image_points[9+i]['point_m']
        if hit is None or not routes[f'{side}_forearm']['visible_views']:
            inferred.append(dict(part=site,status='unobserved'))
            continue
        palm = vertices[atlas[site]].mean(0)
        hip,knee=joints[[1+i,4+i]]
        axis=knee-hip
        thigh_position=hip+np.clip((palm-hip)@axis/(axis@axis),.10,.85)*axis
        thigh_dist=float(np.linalg.norm(palm-thigh_position-[0.,0.,.05]))
        rail_dist=float(scene.cad.nearest(palm[None],rail).distance_m[0]) if rail in scene.cad.regions else None
        relation=None
        if rail_dist is not None and rail_dist <= .095 and rail_dist < thigh_dist+.012:
            relation=rail
        elif thigh_dist <= .110:
            relation=thigh
        if relation:
            graph.append(_contact(site,relation,atlas,'touch',tier='conditional_secondary'))
        inferred.append(dict(part=site, status='touch_proposed' if relation else 'free_or_uncertain',
                             region=relation, rail_distance_m=rail_dist, near_thigh_m=thigh_dist,
                             wrist_views=image_points[9+i]['support']))
    return graph,inferred


def _score_inputs(scorer, job, model, body):
    if job['reference'] is not None:
        q,t,betas=job['reference']
        source_ref=ShapeBodyModel(model,betas)
        _,joints=decode(source_ref,q,t)
        contacts=[dict(body_part=e['part'],surface=e['surface'],role=e['load']) for e in job['score_edges']]
        readings=_intent_readings(scorer,job['id'],contacts,joints)
        rq,rt,_=retarget(source_ref,body,q,t,job['cad'],job['spec'].kind,job['region'],apply_cad=False)
        return readings,(rq,rt)
    b=[]
    for edge in job['score_edges']:
        if edge['state'] != 'contact' or edge['load'] not in ('support','touch'):
            continue
        kind='support' if edge['load']=='support' else 'contact'
        b.append(dict(kind=kind,part=edge['part'],surface=edge['surface'],
                      value='bearing' if kind=='support' else 'touch',state='visible',required=True,
                      views=['01_main','02_aux','03_aux']))
    return scorer.validate_readings([dict(id=job['id'],clauses=b)]),None


def _angle(a,b):
    return float(np.rad2deg(np.arccos(np.clip(a@b/max(1.e-12,np.linalg.norm(a)*np.linalg.norm(b)),-1.,1.))))


def _metrics(body, q, t, camera_rows, observations, ref):
    mesh,joints=decode(body,q,t)
    residual=[]
    for c in camera_rows:
        raw=observations[c['id']]
        if raw is None:
            continue
        idx=[k for k in COCO if raw[1][k]>.30]
        if idx:
            estimate,depth=project(joints[[COCO[k] for k in idx]],c)
            residual.extend(np.linalg.norm(estimate[depth>.05]-raw[0][np.array(idx)[depth>.05]],axis=1))
    result=dict(dwp_reprojection_mean_px=float(np.mean(residual)) if len(residual) else None,
                dwp_reprojection_count=len(residual))
    if ref:
        rv,rj=decode(body,*ref)
        dif=np.linalg.norm(joints[:22]-rj[:22],axis=1)*1000.
        qa=np.asarray(q,dtype=float)
        qb=np.asarray(ref[0],dtype=float)
        rotations=(Rotation.from_rotvec(qa).inv()*Rotation.from_rotvec(qb)).magnitude()*180/np.pi
        values={}
        atlas=sample_atlas(body)
        for side in ('left','right'):
            palm=atlas[f'{side}_palm']
            wrist=20+int(side=='right')
            def normal(v,j):
                patch=v[palm]-v[palm].mean(0)
                u=np.linalg.svd(patch,full_matrices=False)[2][-1]
                return u if u@(v[palm].mean(0)-j[wrist])>=0 else -u
            values[f'{side}_palm_normal_deg']=_angle(normal(mesh,joints),normal(rv,rj))
        result.update(mpjpe_mm=float(dif.mean()),root_mm=float(dif[0]),
                      elbow_angle_deg=float(rotations[18:20].mean()), ankle_angle_deg=float(rotations[7:9].mean()),**values)
    return result


def _cached_body(model, betas):
    key=(str(model),tuple(betas))
    if key not in _WORKER:
        body=ShapeBodyModel(model,betas)
        _WORKER[key]=body,StaticVerifier(body,**VERIFY)
    return _WORKER[key]


def _exact_visual(evidence):
    cert=evidence['strict_certificate']
    return [a for a,_ in cert['cad']['surface_pairs']]+[n for pair in cert['self_intersection']['new_pairs'] for n in pair]


def solve_route(job):
    model=job['model']
    start=perf_counter()
    source,_=_cached_body(model,NEUTRAL)
    target,verifier=_cached_body(model,job['betas'])
    cad=OriginalMesh(job['vertices'],job['faces'],job['regions'])
    job['cad']=cad
    if 'scorer' not in _WORKER:
        _WORKER['scorer']=_load_scorer()[0]
    scorer=_WORKER['scorer']
    method=job['method']
    q,t,meta=job['front']
    identity=dict(scene=job['id'],target=job['shape'],betas=job['betas'],method=method,cohort=job['cohort'],
                  image_gate=job['image_gate'],model_status=meta.get('status'),front=meta)
    if q is None:
        return dict(identity,status='coarse_unavailable',seconds=perf_counter()-start)
    folder=job['folder']
    q,t,root=retarget(source,target,q,t,cad,job['spec'].kind,job['region'])
    readings,ref=_score_inputs(scorer,job,model,target)
    atlas=sample_atlas(target)
    contacts=[dict(e,samples=atlas[e['body_part']].tolist()) for e in job['contacts']]
    graph=job['routes']
    core={f"{e['body_part'].split('_')[0]}_{'forearm' if e['body_part'].endswith('_palm') else 'shin'}"
          for e in contacts if e['role']=='support' and e['tier']=='mandatory_core'
          and e['body_part'].endswith(('_sole','_palm'))}
    alternatives=[]
    completions={}
    forced=set()
    for limb, options in graph.items():
        if options['visible_views'] == 0:
            answer=complete_limb(target,cad,q,t,limb,core=limb in core,verifier=verifier,contacts=contacts)
            completions[limb]=dict(status=answer.status,receipts=answer.receipts)
            if answer.status=='need_more_views':
                forced.add(limb)
            elif answer.q is not None:
                q=answer.q
        for row in options['alternatives']:
            edited=aim_limb(target,q,t,limb,row['unit'])
            if edited is not None:
                alternatives.append((limb,edited))
    case=Case(job['id'],job['spec'].kind,q,t,(q,t),target,verifier,cad,contacts,[],
              np.array([[1.,0.,0.],[0.,0.,-1.]]),readings,{})
    # Every conflict branch changes just one hinge of the completed primary pose.
    branches=[q,*route_conflicts(q,alternatives,limit=8)]
    outcomes=[]
    coarse=_metrics(target,q,t,job['cameras'],job['observations'],ref)
    save_shape_pose(folder/'coarse.npz',q,t,target.betas.numpy())
    limit=perf_counter()+job['case_seconds']
    for index, trial in enumerate(branches):
        candidate=replace(case,q=trial)
        decision=analyze(target,cad,trial,t,contacts,job['spec'])
        if not decision.accepted or forced:
            pose=(trial,t)
            runtime=dict(search_s=0.,steps=0,timed_out=False)
        else:
            # Divide the remaining paired budget across all pending proposals.
            deadline=perf_counter()+max(0.,limit-perf_counter())/(len(branches)-index)
            pose,runtime=_search(candidate,decision,deadline)
        checks=evaluate(verifier,*pose,cad,decision.contacts,scorer=scorer,readings=readings,
                        decision=decision,spec=job['spec'],anchor=(trial,t))
        metrics=_metrics(target,*pose,job['cameras'],job['observations'],ref)
        # Selection sees only the shared predicted graph and independent geometry.
        # Scoring intent stays in the receipt and does not influence routing.
        rank=(checks['track_a']['physical'],checks['track_b']['physical'],
              checks['strict_certificate']['status']=='pass',
              -(metrics['dwp_reprojection_mean_px'] or 1.e3), -index)
        outcomes.append((rank,pose,checks,asdict(decision),runtime,metrics,index))
        if perf_counter()>=limit and len(outcomes)<len(branches):
            break
    _, pose, checks, decision, runtime, metrics, index=max(outcomes,key=lambda row:row[0])
    status=('need_more_views' if forced else 'funnel_reject' if not decision['accepted'] else 'evaluated')
    gate_ok=job['image_gate']=='pass' and status=='evaluated' and meta.get('status')!='anchor_fallback'
    save_shape_pose(folder/'final.npz',*pose,target.betas.numpy())
    output=dict(identity,status=status,coarse=coarse,final=metrics,root=root,
                completions=completions,need_more_views=sorted(forced),candidate_count=len(branches),
                evaluated_count=len(outcomes),selected=index,decision=decision,
                certificates=checks,search=runtime,seconds=perf_counter()-start,
                evaluated_track_a=checks['track_a']['intent']['joint'],evaluated_track_b=checks['track_b']['intent']['joint'],
                e2e_track_a=bool(gate_ok and checks['track_a']['intent']['joint']),
                e2e_track_b=bool(gate_ok and checks['track_b']['intent']['joint']),
                highlights=_exact_visual(checks),
                candidates=[dict(id=o[6], decision=o[3], strict_status=o[2]['strict_certificate']['status'],
                                 a=o[2]['track_a']['physical'],b=o[2]['track_b']['physical'],search=o[4]) for o in outcomes])
    return output


def _render_pose(path, scene, camera, model, highlights=()):
    from .body import load_shape_pose

    q,t,betas=load_shape_pose(path)
    body,_=_cached_body(model,betas)
    mesh,_=decode(body,q,t)
    k,r,tr=(np.asarray(camera[n]) for n in ('K','R','t'))
    eye=-r.T@tr
    size=(camera['width'],camera['height'])
    calibration=(k,r,tr,eye,0.,eye)
    try:
        cm,cz,cvis=_raster(scene.cad.vertices,scene.cad.faces,size,calibration)
        bm,bz,bvis=_raster(mesh,body.faces,size,calibration)
    except ValueError:
        return Image.new('RGB',size,(248,249,251))
    cad=_rgb(scene.cad.vertices,scene.cad.faces,cm,cvis)
    human=_rgb(mesh,body.faces,bm,bvis)
    human=np.clip(human.astype(float)*[1.52,.86,.63],0,255).astype(np.uint8)
    mask=bvis & (~cvis | (bz<cz))
    cad[mask]=human[mask]
    image=Image.fromarray(cad)
    if highlights:
        vertices_uv,z=project(mesh,camera)
        d=ImageDraw.Draw(image,'RGBA')
        for i in sorted(set(highlights)):
            ids=body.faces[i]
            if np.all(z[ids]>.05):
                d.polygon(list(map(tuple,vertices_uv[ids])),outline=(232,30,52,170))
    return image


def render_board(scene, base, passports, model):
    panel=(300,225)
    columns=('RGB','CAD gate','A coarse','B coarse','A final','B final')
    for shape,_ in scene.targets:
        image=Image.new('RGB',(6*panel[0],3*(panel[1]+25)),(240,243,248))
        painter=ImageDraw.Draw(image)
        for row,(camera,rgb) in enumerate(zip(scene.cameras,scene.images,strict=True)):
            y=row*(panel[1]+25)
            paths=[rgb,base/'gates'/f"{camera['id']}-gate.png",
                   *[base/shape/m/f'{stage}.npz' for stage in ('coarse','final') for m in ('A','B')]]
            for col,path in enumerate(paths):
                x=col*panel[0]
                painter.text((x+8,y+6),f"{scene.id} / {shape} / {camera['id']} / {columns[col]}",fill='black')
                if path.is_file():
                    if path.suffix=='.npz':
                        result=passports[shape,path.parent.name]
                        draw=_render_pose(path,scene,camera,model,result.get('highlights',()) if path.stem=='final' else ())
                    else:
                        draw=Image.open(path).convert('RGB')
                    image.paste(draw.resize(panel,Image.Resampling.LANCZOS),(x,y+25))
                else:
                    painter.text((x+75,y+125),'Unavailable',fill='black')
        image.save(base/f'{shape}-three-view-board.png')


def dedup_passes(scene, base, rows, model):
    from .body import load_shape_pose

    groups={}
    for shape,_ in scene.targets:
        pool=[]
        for row in rows:
            if row['target']!=shape or not row.get('e2e_track_b'):
                continue
            q,t,betas=load_shape_pose(base/shape/row['method']/'final.npz')
            body,_=_cached_body(model,betas)
            joints=joints_only(body,q,t)
            topo=tuple((e['body_part'],e['surface'],e['role']) for e in row['decision']['contacts'])
            pool.append(PoseEntry(row['method'],joints,topo,scene.spec.kind))
        groups[shape]=deduplicate(pool)
    return groups


def _jsonable(value):
    if isinstance(value,np.ndarray):
        return value.tolist()
    if isinstance(value,dict):
        return {k:_jsonable(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value,np.generic):
        return value.item()
    return value


def _report(rows, gates, reports, elapsed):
    text=['# P5B 路线 A/B 离线同案对照','',
          '一组图像对应两个目标体型。图像质检通过、模型提供有效姿态、边界准入与双轨联合评分共同决定端到端交付。质检未通过的案例继续生成影子回放，用于同案定位误差。','',
          '| 路线 | 合成组×体型 | 历史组×体型 | 粗姿有效 | 漏斗拦截 | 物理 A/B（含影子回放） | 端到端 A/B |',
          '| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    for method in ('A','B','B_vposer'):
        group=[r for r in rows if r['method']==method]
        if not group:
            continue
        counts=Counter(r['cohort'] for r in group)
        real=sum(r['status']!='coarse_unavailable' and r['model_status']!='anchor_fallback' for r in group)
        phys=[sum(r.get('certificates',{}).get(k,{}).get('physical',False) for r in group) for k in ('track_a','track_b')]
        text.append(f'| {method} | {counts["synthetic"]} | {counts["historical"]} | {real} | '
                    f'{sum(r["status"]=="funnel_reject" for r in group)} | {phys[0]}/{phys[1]} | '
                    f'{sum(r.get("e2e_track_a",False) for r in group)}/{sum(r.get("e2e_track_b",False) for r in group)} |')
    g=Counter(gates.values())
    text+=['',f'图像组级质检通过 {g["pass"]}，拒绝 {g["reject"]}，证据不足 {g["uncertain"]}。',
           '历史 AI RGB 使用离线木色与人物前景分离，合成使用已封存渲染可见性或同源标注。两者的质检证据强度不同。',
           '真实历史图没有完整三维真值。DWPose 同像素重投影只用于定位问题。下表只比较含独立合成 3D 参考的成对粗姿，目标体型的三维参考保持已知关节旋转与公制骨盆锚点。','',
           '| 指标 | 配对数 | A 中位 | B 中位 | B 更优格数 |','| --- | ---: | ---: | ---: | ---: |']
    a_and_b={(r['scene'],r['target'],r['method']):r for r in rows}
    for key in ('mpjpe_mm','root_mm','elbow_angle_deg','ankle_angle_deg','left_palm_normal_deg','right_palm_normal_deg'):
        values=[]
        for r in rows:
            if r['method']!='A' or key not in r.get('coarse',{}):
                continue
            b=a_and_b[r['scene'],r['target'],'B']
            if b['model_status']!='anchor_fallback' and key in b.get('coarse',{}):
                values.append((r['coarse'][key],b['coarse'][key]))
        if values:
            a,b=np.array(values).T
            text.append(f'| {key} | {len(a)} | {np.median(a):.2f} | {np.median(b):.2f} | {(b<a).sum()} |')
    text+=['','## 逐组图板','']
    for scene in reports:
        text.append(f'- [{scene}](cases/{scene}/neutral-three-view-board.png)')
    text+=['',f'本次墙时 {elapsed:.1f} 秒。每个目标与方法目录含原生粗姿、精修、冻结物理证书、候选和路由记录。']
    return '\n'.join(text)+'\n'


def main(argv=None):
    from unified_v1 import verify_manifest
    from unified_v1._core.dwpose import DETECTOR_NAME, DWPose, POSE_NAME
    from unified_v1.runtime import ASSETS

    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',type=Path,required=True)
    p.add_argument('--output',type=Path)
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--case-seconds',type=float,default=75.)
    p.add_argument('--scene',action='append',default=[])
    args=p.parse_args(argv)
    configure_threads()
    cv2.setNumThreads(1)
    cv2.setRNGSeed(1103)
    begin=perf_counter()
    output=(args.output or AUDIT/datetime.now(timezone.utc).strftime('p5b-e2e-route-ab-%Y%m%dT%H%M%SZ')).resolve()
    if output.parent!=AUDIT or not output.name.startswith('p5b-e2e-route-ab-'):
        raise ValueError('Choose a new P5B audit directory.')
    output.mkdir(exist_ok=False)
    (output/'cases').mkdir()
    inputs=Inputs()
    model=inputs.bind(args.model)
    verify_manifest(smplx_path=model)
    for filename in (DETECTOR_NAME,POSE_NAME):
        inputs.bind(ASSETS/filename)
    source,_=_cached_body(model,NEUTRAL)
    scenes=[s for s in load_scenes(inputs,source,output) if not args.scene or s.id in args.scene]
    if not scenes or set(args.scene)-{s.id for s in scenes}:
        raise ValueError('Unknown P5B scene selection.')
    detector=DWPose(ASSETS)
    routes=RouteB(model,output/'pretrained-offline')
    requests=[]
    gates={}
    staged=[]
    for scene in scenes:
        base=output/'cases'/scene.id
        (base/'gates').mkdir(parents=True)
        raw,provenance=detect(scene,detector)
        entry=grade_images(scene,raw,base/'gates')
        gates[scene.id]=entry['status']
        filtered_raw=filtered(scene.cameras,raw)
        cameras=list(map(read_camera,scene.cameras))
        points=triangulated(cameras,filtered_raw)
        branches=limb_pairs(cameras,filtered_raw)
        primary, consistent=primary_observations(cameras,filtered_raw,points,branches)
        try:
            a=body_seed(source,scene.cameras,primary,consistent,scene.spec.kind)
        except (ValueError,RuntimeError) as exc:
            a=(None,None,dict(status='coarse_failed',reason=str(exc)))
        contacts,readout=read_contacts(scene,source,*a[:2],consistent,branches)
        bound_cameras=[dict(c,bbox_xyxy=raw[c['id']][2].tolist()) if raw[c['id']] is not None else c for c in scene.cameras]
        if scene.spec.kind != 'seated':
            requests.append((scene.id,bound_cameras,scene.images))
        _write(base/'image-evidence.json',dict(gate=entry,detector_provider=provenance,raw=raw,
                                              filtered=filtered_raw,triangulation=points,primary_triangulation=consistent,
                                              limbs=branches,
                                              inferred_contacts=contacts,readout=readout))
        staged.append((scene,base,bound_cameras,raw,filtered_raw,branches,a,contacts))
        print('FRONT_A',scene.id,entry['status'],a[2]['status'],flush=True)
    if requests:
        try:
            routes.run_multihmr(requests)
        except (ValueError,RuntimeError,OSError,subprocess.SubprocessError) as exc:
            (output/'multihmr-preflight-error.txt').write_text(str(exc),encoding='utf-8')
    jobs=[]
    for scene,base,cameras,raw,observations,branches,a,contacts in staged:
        extra={}
        try:
            if scene.spec.kind=='seated':
                b=routes.predict_chair(scene.id,cameras,scene.images,scene.cad,scene.region,legacy_asset=scene.legacy_asset)
            elif a[0] is not None:
                b=routes.predict_hmr(scene.id,cameras,scene.images,source,a[:2])
            else:
                b=(None,None,dict(status='metric_anchor_missing'))
        except (ValueError,RuntimeError,OSError,subprocess.SubprocessError) as exc:
            b=(None,None,dict(status='coarse_failed',reason=str(exc)))
        if scene.spec.kind!='seated':
            if b[0] is not None and b[2]['status']=='ok':
                try:
                    extra['B_vposer']=routes.fit_vposer(*b[:2],cameras,raw)
                except (ValueError,RuntimeError,OSError,subprocess.SubprocessError) as exc:
                    extra['B_vposer']=(None,None,dict(status='coarse_failed',reason=str(exc)))
            else:
                extra['B_vposer']=(None,None,dict(status='hmr_prior_unavailable'))
        print('FRONT_B',scene.id,b[2].get('status'),b[2].get('reason',''),flush=True)
        for shape,betas in scene.targets:
            for method,front in {'A':a,'B':b,**extra}.items():
                dest=base/shape/method
                dest.mkdir(parents=True)
                jobs.append(dict(id=scene.id,cohort=scene.cohort,spec=scene.spec,region=scene.region,
                                 cameras=scene.cameras,observations=observations,vertices=scene.cad.vertices,
                                 faces=scene.cad.faces,regions=scene.cad.regions,image_gate=gates[scene.id],
                                 score_edges=scene.score_edges, reference=scene.reference, routes=branches,
                                 model=model, shape=shape,betas=betas,contacts=contacts,method=method,
                                 front=front,folder=dest,case_seconds=args.case_seconds))
    source_names=(Path(__file__).name,'p5b_inputs.py','p5b_route_a.py','p5b_route_b.py',
                  'wholebody_orientation.py','image_cad_gate.py','occlusion_limb_completer.py',
                  'boundary_funnel.py','dual_track_evaluator.py','p4_joint_search.py')
    for name in source_names:
        inputs.bind(Path(__file__).with_name(name))
    for scene in scenes:
        for path in scene.images:
            inputs.bind(path)
    _write(output/'input-lock.json',dict(commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
                  inputs={str(p):v for p,v in inputs.hashes.items()},cases=[s.id for s in scenes],
                  cameras={s.id:s.cameras for s in scenes},case_seconds=args.case_seconds,training=0,
                  network_downloads=0,external_api=0,
                  command=[sys.executable,'-B','-m',__spec__.name,*sys.argv[1:]]))
    rows=[]
    with ProcessPoolExecutor(max_workers=args.workers,initializer=configure_threads) as pool:
        from concurrent.futures import as_completed
        futures={pool.submit(solve_route,job):job for job in jobs}
        for future in as_completed(futures):
            job=futures[future]
            result=future.result()
            _write(job['folder']/'receipt.json',result)
            rows.append(result)
            print('BACKEND',result['scene'],result['target'],result['method'],result['status'],
                  result.get('e2e_track_b'),round(result['seconds'],2),flush=True)
    boards=[]
    for scene,base,*_ in staged:
        group=[r for r in rows if r['scene']==scene.id]
        _write(base/'semantic-dedup.json',dedup_passes(scene,base,group,model))
        render_board(scene,base,{(r['target'],r['method']):r for r in group},model)
        boards.append(scene.id)
    inputs.verify_unchanged()
    elapsed=perf_counter()-begin
    _write(output/'metrics.json',dict(gates=gates,rows=rows,seconds=elapsed))
    (output/'REPORT.md').write_text(_report(rows,gates,boards,elapsed),encoding='utf-8')
    print(output,flush=True)


if __name__=='__main__':
    main()
