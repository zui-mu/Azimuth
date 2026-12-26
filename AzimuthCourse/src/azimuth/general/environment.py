"""Small post-fit proposals; full mesh guard, no assumed supports."""
from pathlib import Path
import json
import numpy as np
import igl
from . import b1_physics as lower,b2_physics as upper
from .checks import prior,crossings
from .cad_exact import check_meshes
from .g1 import JOINT_IDS
from .fitting import predict

def checks(body,mesh,floor,g,*,ledger=None):
    v=g['vertices']
    z=v[:,2]-floor
    exact=check_meshes(v,body.faces,mesh,body_opening_edges=32)
    inside=exact['inside_body_ids']
    d=mesh.nearest(v).distance_m
    # Canonical root removes rotation noise from triangle classification.
    q=g['q'].copy();q[0]=0
    canon=predict(body,q,np.zeros(3,np.float32))['vertices']
    hit=crossings(canon,body.faces)
    if ledger is not None:ledger.update(local=canon,hit=hit)
    parts=body.weights.numpy().argmax(1)
    gaps,depths={},{}
    for i in np.unique(parts):
        region=parts==i
        gaps[str(i)]=[max(0,z[region].min())*1000,d[region].min()*1000]
        depths[str(i)]=max(d[[int(x) for x in inside if parts[int(x)]==i]],default=0)*1000
    return dict(ground_mm=max(0,-z.min()*1000),cad=exact['status'],pairs=exact['surface_pair_count'],
        inside=len(inside),wrapped=exact['inside_cad_vertices'],depth_mm=max(depths.values()),parts_mm=depths,
        contact_gaps_mm=gaps,penetrating=inside,intersection_faces=exact['surface_pairs'],
        strict_self=hit['strict'],self_pairs=len(hit['pairs']),limits=prior(q),certification='NOT_CERTIFIED',
        statics='NOT_CHECKED',support='NOT_CHECKED')

def visual(g,review):
    c,_,d,_=review
    j=g['joints'][JOINT_IDS]
    ok=d['valid_3d']
    r=np.linalg.norm(j[ok]-d['points_m'][ok],axis=1)
    px=[np.linalg.norm(cam.project(j[k])[0]-c.uv_px[v,k]) for v,cam in enumerate(c.cameras) for k in range(12) if d['support_views'][k,v]]
    return np.mean(px),np.average(r*1000,weights=d['reliability_3d'][ok])

def guard(a,b):
    if set(b['strict_self'])-set(a['strict_self']):return 'new_self'
    if set(b['limits']['violations'])-set(a['limits']['violations']):return 'limits'
    for i,x in a['contact_gaps_mm'].items():
        for u,v in zip(x,b['contact_gaps_mm'][i]):
            if u<=5 and v>8:return 'lost_proximity'
        if b['parts_mm'][i]>a['parts_mm'][i]+.1:return 'new_depth'
    for key in ['pairs','wrapped','ground_mm','depth_mm','inside']:
        if b[key]>a[key]+1e-4:return 'worse_'+key
    if not any(b[k]+.01<a[k] for k in ['pairs','inside','depth_mm','ground_mm']) and len(b['strict_self'])>=len(a['strict_self']):return 'no_gain'
    return ''

def refine(body,mesh,floor,base,rev,fitter,enable=True):
    before=checks(body,mesh,floor,base)
    best,after=base,before
    trace=[]
    def consider(label,g):
        nonlocal best,after
        drift=np.linalg.norm(base['joints']-g['joints'],axis=1).max()*1000
        change=np.subtract(visual(g,rev),visual(base,rev))
        if drift>22 or change[0]>1 or change[1]>4:reason='visual'
        elif np.array_equal(g['vertices'],base['vertices']):reason='unchanged'
        else:
            b=checks(body,mesh,floor,g)
            reason=guard(before,b) or guard(after,b)
            if not reason:best,after=g,b
        trace.append(dict(label=label,drift_mm=drift,visual_delta=change,reason=reason,accepted=not reason))
    if enable and mesh.closed:
        if fitter is not None and abs(floor)<1e-7:
            cfg=lambda name:json.loads(Path(__file__).with_name(name+'_policy.json').read_text())
            pol=cfg('b1_v2');p=cfg('b2_v1')
            scene=lower.Scene(body,mesh)
            q,t=base['q'],base['t']
            q1,t1,log=lower.refine(scene,q,t,fitter,pol)
            trace.append(log)
            consider('B1',predict(body,q1,t1))
            limits={int(k):np.deg2rad([axes[x] for x in 'xyz']) for k,axes in p['component_limits_deg'].items()}
            q2,t2,log=upper.refine(scene,upper.HandBodyCollision(body),best['q'],best['t'],q,t,fitter,None,
                {c.id:c for c in rev[0].cameras},limits,p['settings'],pol,p['joint_limits_sha256'])
            trace.append(log)
            consider('B2_geometry10',predict(body,q2,t2))
        else:
            # Rotate only involved distal joints. No root translation or floor attraction.
            v=base['vertices'];ix=np.union1d(np.flatnonzero(v[:,2]<floor),np.array(before['penetrating'],int))
            if len(ix):
                ids=body.weights.numpy()[ix].argmax(1)
                axes=[]
                for j in range(2):
                    if np.isin(ids,[4+j,7+j,10+j]).any():axes.extend([(7+j,0),(4+j,0)])
                    if np.isin(ids,[18+j,20+j,*range(25+15*j,40+15*j)]).any():axes.extend([(20+j,2),(18+j,1)])
                ranked=[]
                for deg in [3,-3,6,-6]:
                    for i,axis in axes:
                        if len(ranked)>=18:break
                        q=base['q'].copy();q[i,axis]+=np.deg2rad(deg)
                        g=predict(body,q,base['t'])
                        low=g['vertices'][ix].astype(float)
                        depth=igl.signed_distance(low,mesh.vertices,mesh.faces,igl.SignedDistanceType.SIGNED_DISTANCE_TYPE_PSEUDONORMAL)[0]
                        ranked.append((np.minimum(depth,low[:,2]-floor).clip(max=0).sum(),(i,axis,deg),g))
                for _,label,g in sorted(ranked,key=lambda x:-x[0])[:4]:
                    consider(label,g)
    return best,before,after,trace
