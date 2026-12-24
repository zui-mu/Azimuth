"""Independent scorer. Run only after sealing the predictions."""
import csv
from pathlib import Path
from types import SimpleNamespace
import time
import numpy as np
import torch
from scipy.spatial.transform import Rotation
from training.datasets.target_decoder_dataset import deserialize_entries, _pose_signature
from training.evaluation.decoder_dev import score, SIDES
from training.evaluation.regression_dev import make_context, measure_palms, assess_mesh
from azimuth.core.collision import triangle_box_hits
from azimuth.solver.refiner.upper_refiner import evaluate_thigh_contact
from .runner import D, R, P, Z, G, B, sha, read, emit, setup, validate, UnifiedV1


def verify(a):
    folder=D/f'A{a}'
    s=read(folder/'seal.json')
    assert s['arm']==a and s['protocol']==sha(P)
    expected={f'{i:03}.{suffix}' for i in range(48) for suffix in ('npz','json')}
    if set(s['files'])!=expected or any(sha(folder/k)!=v for k,v in s['files'].items()):
        raise ValueError('incomplete or changed predictions')
    for role,m in zip(('local','regression','gate','decoder'),s['models']):
        assert m['sha256']==(sha(G) if role=='gate' and a==4 else read(B)['models'][role]['sha256'])
    for i,id_ in enumerate(read(P)['ids']):
        record=read(folder/f'{i:03}.json')
        assert all(record[k]==v for k,v in id_.items())
        with np.load(folder/f'{i:03}.npz') as q:
            validate(q)


def seat(g,ref):
    result={}
    patterns=[]
    errors=[]
    for prefix,geo in [('',g),('reference_',ref)]:
        pattern=[]
        for side in SIDES:
            v=geo['seat_gap_mm'][side]
            ok=None if v is None else bool(-.1<=v<=5)
            result.update({prefix+'seat_'+side+'_gap_mm':v,prefix+'seat_'+side+'_in_window':ok,
                           prefix+side+'_state':'unknown' if v is None else 'contact' if ok else
                           'penetration' if v<-.1 else 'away'})
            pattern.append(ok)
        patterns.append(pattern)
        result[prefix+'seat_contact_pattern']=pattern
        result[prefix+'seat_bilateral']=all(pattern)
    valid=all(None not in p for p in patterns)
    if valid:
        errors=[abs(g['seat_gap_mm'][s]-ref['seat_gap_mm'][s]) for s in SIDES]
    gaps=[x for x in g['seat_gap_mm'].values() if x is not None]
    return dict(**result,seat_pattern_match=valid and patterns[0]==patterns[1],
                seat_unknown=not valid,seat_gap_mae_mm=np.mean(errors) if valid else None,
                seat_gap_max_error_mm=max(errors,default=None),seat_min_mm=min(gaps,default=None),
                seat_min_ok=bool(gaps and -.1<=min(gaps)<=5))


def classify(foot):
    if all(-.1<=x<=8 for x in foot.values()):
        return 'ground'
    return 'lift' if min(foot.values())>=15 else 'other'


def evaluate(e,ctx,res,v,j,faces,ref):
    r=e['item']['row']
    s=score(e,ctx,res,v,j)
    asset=res.assets[r.furniture]
    raw=s['score']
    g=raw['geometry']
    out={k:s[k] for k in ('strict','action','feet_correct','hands','collision_free','body_clear',
                           'armrest_intersections','forearm_torso')}
    fore=sum(triangle_box_hits(v[faces],box['min'],box['max']) for box in asset['collision_boxes']
             if 'armrest' in box['name'])
    err=np.linalg.norm(j-e['item']['reference_joints'].numpy(),axis=1)*1000
    out.update(seat(g,ref))
    out.update(mpjpe22=raw['mpjpe_mm'],mpjpe55=err.mean(),pelvis=err[0],
        ground_mm=g['ground_penetration_mm'],cad_mm=g['maximum_sampled_penetration_mm'],
        body_hits=raw['body_intersection_counts'],cad_hits={k:x for k,x in g['intersecting_triangles_by_component'].items() if x},
        enclosed=g['components_enclosed_by_human_mesh'],forearm_rail_faces=fore)
    palms=measure_palms(v,asset,ctx.regions)
    for side,n in zip(SIDES,(0,1)):
        for joint,idx in [('shoulder',16),('elbow',18),('wrist',20),('knee',4),('ankle',7)]:
            out[side+'_'+joint]=err[idx+n]
        foot=g['feet_gap_mm'][side]
        out[side+'_foot']=classify(foot)
        for part,h in foot.items():
            out[side+'_'+part]=h
            out['ref_'+side+'_'+part]=ref['feet_gap_mm'][side][part]
        hand=raw['hands'][side]
        thigh=evaluate_thigh_contact(hand)
        out[side+'_hand_ok']=s['hand_pass'][side]
        out[side+'_rail_inside']=palms[side]['regions_inside']
        out[side+'_rail_near']=palms[side]['regions_near']
        out[side+'_normal_down']=palms[side]['normal_down']
        for surf in ('rail','thigh'):
            out[side+'_'+surf+'_second_mm']=sorted(p[surf+'_distance_mm'] for p in hand['patches'].values())[1]
        if side==r.hand_side:
            out.update(semantic=hand['thigh'],double_patch=thigh['strict_two_patch_support'],
                       thigh_gap2=thigh['second_gap_mm'],active_hand_ok=s['hand_pass'][side])
    out['support_ok']=all(out[k+'_foot']=='ground' for k in SIDES if k!=r.lift_side)
    return out


def gate_fields(r,record):
    out={}
    for side in SIDES:
        target=(['rail','thigh','hover'].index(r.hand_state) if side==r.hand_side else 2)
        g=record['gate'][side]
        p=np.asarray(g['probabilities'])
        prefix='active' if side==r.hand_side else 'inactive'
        out[prefix+'_correct']=out[side+'_correct']=record['solver']['frozen_hand_route'][SIDES.index(side)]==target
        out[prefix+'_nll']=-np.log(max(1e-15,p[target]))
        out[prefix+'_brier']=np.sum((p-np.eye(3)[target])**2)
        for key in ['probabilities','boundaries_m','temperature','state','valid']:
            out[side+'_gate_'+key]=g[key]
    return out


def table(name,rows):
    with (D/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)


@torch.inference_mode()
def main():
    setup()
    start=time.perf_counter()
    assert sha(P)==P.with_suffix('.sha256').read_text()
    for a in range(10):
        verify(a)
    assert sha(Z/'scoped.pt')==read(Z/'handoff.json')['files']['scoped.pt']['sha256']
    dev=deserialize_entries(torch.load(Z/'scoped.pt',weights_only=True)['validation'])
    model=UnifiedV1().eval()
    ctx=make_context(model.body,model.regions)
    faces=np.concatenate([ctx.body_faces[s+'_forearm'] for s in SIDES])
    res=SimpleNamespace(body=model.body,assets={e['item']['row'].furniture:read(R/e['item']['row'].furniture) for e in dev})
    assert len(dev)==48 and len(res.assets)==2
    files=read(Z/'dataset.json')['files']
    refs=[]
    for i,e in enumerate(dev):
        item=e['item']
        r=item['row']
        identity=read(P)['ids'][i]
        assert r.id==identity['case'] and _pose_signature(R/r.pose)==r.pose_sha256
        assert sha(R/r.views/'registration.json')==r.registration_sha256
        assert sha(R/r.views/'cameras.json')==r.cameras_sha256
        assert all(sha(R/r.views/k)==v for k,v in r.image_sha256)
        assert sorted(identity['rgb'])==sorted(v for k,v in r.image_sha256)
        for k in (r.furniture,r.mesh,r.pose):
            assert sha(R/k)==files[k]
        with np.load(R/r.mesh) as mesh:
            refs.append(assess_mesh(mesh['vertices'],model.body.faces,res.assets[r.furniture],model.body.template))
    emit(D/'reference.json',refs)
    rows=[]
    cache={}
    for a in range(11):
        for i,e in enumerate(dev):
            item=e['item']
            r=item['row']
            folder=D/f'A{a%10}'
            record=read(folder/f'{i:03}.json')
            solver=record['solver']
            with np.load(folder/f'{i:03}.npz') as q:
                changed=not all(np.array_equal(q['pre_'+k],q['post_'+k]) for k in ('pose','translation'))
                for stage in ['pre','post']:
                    st='pre' if a==10 else stage
                    v,j,pose,t=[q[st+'_'+k] for k in ('vertices','joints','pose','translation')]
                    key=(i,v.tobytes(),j.tobytes())
                    hit=key in cache
                    if not hit:
                        cache[key]=evaluate(e,ctx,res,v,j,faces,refs[i])
                    rot=model.decoder.frames(torch.stack([torch.from_numpy(pose),item['pose']]),
                        torch.stack([torch.from_numpy(t),item['translation']]))[1].numpy()
                    angles=np.rad2deg(Rotation.from_matrix(rot[0]@rot[1].transpose(0,2,1)).magnitude())
                    delta=Rotation.from_rotvec(pose.astype(float))*Rotation.from_rotvec(item['pose'].numpy().astype(float)).inv()
                    local=np.rad2deg(delta.magnitude())
                    rows.append(dict(arm=f'A{a}',index=i,stage=stage,id=r.id,uid=r.uid,pose_sha256=r.pose_sha256,
                        family=r.family,furniture=Path(r.furniture).parent.name,appearance=r.appearance,
                        active=r.hand_side,group=r.hand_state,lift=r.lift_side or 'both_ground',
                        **cache[key],**gate_fields(r,record),left_wrist_deg=angles[20],right_wrist_deg=angles[21],
                        arm_deg=local[[13,14,16,17,18,19,20,21]].mean(),ankle_r_deg=local[8],
                        root=t.tolist(),right_knee_xyz=j[5].tolist(),right_ankle_rot=pose[8].tolist(),
                        robust_px=record['visual'][st].get('robust_mean_px'),route=solver['frozen_hand_route'],
                        applied=solver['applied_route'] if st=='post' else solver['frozen_hand_route'],
                        changed=bool(changed and st=='post'),chosen=solver['chosen'] if st=='post' else 'pre',
                        calls=len(record['calls']) if st=='post' else record['primary'],primary=record['primary'],
                        first_s=record['times']['first'],solver_s=record['times']['solver'] if st=='post' else 0,
                        score_hit=hit))
        print(a,len(cache),round(time.perf_counter()-start,2),flush=True)
    emit(D/'results.json',rows)
    table('case_results',rows)


if __name__=='__main__':
    main()
