"""Score complete, sealed prediction directories only."""
from experiments.ablation.scoring import (torch,np,SimpleNamespace,make_context,UnifiedV1,SIDES,evaluate,gate_fields,table)
from .replay import D,L,R,setup,sha,read,emit,sys
from collections import Counter

@torch.inference_mode()
def run(arm):
    setup()
    folder=D/arm
    seal=read(folder/'seal.json')
    assert seal['inputs']==sha(D/'inputs.json') and len(seal['files'])==240
    assert all(sha(folder/n)==v for n,v in seal['files'].items())
    inventory={x['sample_id']:x for x in read(L/'manifests/inventory_development.json')['rows']}
    model=UnifiedV1().eval()
    ctx=make_context(model.body,model.regions)
    faces=np.concatenate([ctx.body_faces[s+'_forearm'] for s in SIDES])
    rows=[]
    for i,key in enumerate(read(D/'score_ids.json')):
        x=inventory[key]
        r=SimpleNamespace(**x,id=key,uid=key,family=x['family_id'])
        assert sha(R/r.mesh)==r.mesh_sha256 and sha(R/r.geometry_checks)==r.checks_sha256
        gt=torch.from_numpy(np.load(R/r.mesh)['joints_m'])
        ref=read(R/r.geometry_checks)['official_score']['geometry']
        res=SimpleNamespace(body=model.body,assets={r.furniture:read(R/r.furniture)})
        rec=read(folder/f'{i:03}.json')
        trace=rec['solver']
        counts=trace['hand_candidate_counts']
        with np.load(folder/f'{i:03}.npz') as q:
            for stage in ('pre','post'):
                result=evaluate(dict(item=dict(row=r,reference_joints=gt)),ctx,res,q[stage+'_vertices'],q[stage+'_joints'],faces,ref)
                result.update(arm=arm,index=i,id=key,stage=stage,pose=r.pose_sha256,family=r.family,chair=r.furniture_id,
                  group=r.source_identity,side=r.hand_side,hand=r.hand_state,foot=r.foot_state,appearance=r.appearance,
                  near=bool(r.lift_side and min(ref['feet_gap_mm'][r.lift_side].values())<22),
                  reproj=rec['visual'][stage]['raw_mean_px'],elapsed=rec[stage+'_s'],route=trace['chosen'],
                  changed=not np.array_equal(q['pre_pose'],q['post_pose']) or not np.array_equal(q['pre_translation'],q['post_translation']),
                  candidates=sum(int(v.get('generated_geometry_candidates_total') or 0) for v in (counts or {}).values()),
                  exact=sum(v['exact_checked_total'] for v in (trace['upper_budget'] or {}).values()),
                  gate_ok=gate_fields(r,rec)['active_correct'])
                rows.append(result)
    emit(D/(arm+'_scores.json'),rows)
    for stage in ('pre','post'):
        for group in ('original','supp','development'):
            part=[x for x in rows if x['group']==group and x['stage']==stage]
            print(stage,group,len(part),{k:sum(int(x[k]) for x in part) for k in ['strict','action','feet_correct','hands','body_clear','collision_free','gate_ok']},np.mean([x['mpjpe22'] for x in part]))
if __name__=='__main__':run(sys.argv[1])
