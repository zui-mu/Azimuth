"""Separate scorer executed only after all inference has been sealed."""
from .replay import *
from experiments.ablation.scoring import SimpleNamespace, make_context, SIDES, evaluate
from scipy.spatial.transform import Rotation
from collections import defaultdict
from training.evaluation.candidate_metrics import table, summary, group_rows

from experiments.selection.stages import Geometry,gap

def directory(n):
    return dest/n if n in names else T/'A' if n=='A' else T/'B' if n=='B' else D/'1000'

def check():
    seals={}
    for n,path in names.items():
        folder=directory(n)
        seal=read(folder/'seal.json')
        assert len(seal)==216 and all(sha(folder/k)==v for k,v in seal.items())
        assert all(read(folder/f'{i:03}.json')['models']==sha(path) for i in cfg['public'])
        seals[n]=dict(checkpoint=sha(path),predictions=sha(folder/'seal.json'))
    emit(dest/'candidate_runtime_identity.json',seals)

def manual_record(i,n,s):
    folder=directory(n)
    rec=read(folder/f'{i:03}.json')
    trace=rec['solver']
    hand=trace['hand_candidate_counts'] or {}
    return dict(px=rec['visual'][s]['raw_mean_px'],pre_s=rec['pre_s'],post_s=rec['post_s'] if s=='post' else 0.,
                exact=sum(v['exact_checked_total'] for v in (trace['upper_budget'] or {}).values()) if s=='post' else 0,
                generated=sum(int(v.get('generated_geometry_candidates_total') or 0) for v in hand.values()) if s=='post' else 0)


@torch.inference_mode()
def main():
    setup()
    check()
    records={x['sample_id']:x for x in read(L/'manifests/combined_development_v2.json')['rows']}
    ids=read(T/'score_ids.json')
    model0,_,_=model(0)
    ctx=make_context(model0.body,model0.regions)
    faces=np.concatenate([ctx.body_faces[s+'_forearm'] for s in SIDES])
    geom=Geometry(model0)
    rows=[]
    for i in cfg['public']:
        x=records[ids[i]]
        row=SimpleNamespace(**x,id=ids[i],uid=ids[i],family=x['family_id'])
        assert sha(R/row.mesh)==row.mesh_sha256 and sha(R/row.geometry_checks)==row.checks_sha256
        gt=torch.from_numpy(np.load(R/row.mesh)['joints_m'])
        ref=read(R/row.geometry_checks)['official_score']['geometry']
        gt_pose=np.load(R/row.pose)['body_pose'].reshape(-1,3)
        res=SimpleNamespace(body=model0.body,assets={row.furniture:read(R/row.furniture)})
        cache={}
        for n in ['A','B','Best',*names]:
            folder=directory(n)
            with np.load(folder/f'{i:03}.npz') as z:
                changed=any(not np.array_equal(z['pre_'+k],z['post_'+k]) for k in ('pose','translation'))
                for s in ('pre','post'):
                    v,j,q=[z[s+'_'+k] for k in ('vertices','joints','pose')]
                    key=v.tobytes()+j.tobytes()
                    if key not in cache:
                        cache[key]=evaluate(dict(item=dict(row=row,reference_joints=gt)),ctx,res,v,j,faces,ref)
                        torso=v[geom.regions['torso']]
                        for side in SIDES:
                            for part in ('forearm','hand'):
                                region=side+'_'+part
                                cache[key][region+'_gap_mm']=gap(v,torso,np.unique(geom.regions[region]))
                    r=dict(cache[key])
                    for b,side in enumerate(SIDES):
                        for jt,k in [(16+b,'shoulder'),(20+b,'wrist')]:
                            r[side+'_'+k+'_deg']=np.degrees((Rotation.from_rotvec(q[jt])*Rotation.from_rotvec(gt_pose[jt-1]).inv()).magnitude())
                        for k in ('heel','forefoot'):
                            f=side+'_'+k
                            r[f+'_err']=abs(r[f]-r['ref_'+f])
                    r.update(i=i,step=n,stage=s,pose=row.pose_sha256,group=row.source_identity,side=row.hand_side,
                             hand=row.hand_state,foot=row.foot_state,family=row.family,chair=row.furniture_id,
                             appearance=row.appearance,changed=changed and s=='post',**manual_record(i,n,s))
                    rows.append(r)
        if len(rows)%180==0:print(len(rows),flush=True)
    emit(dest/'scored.json',rows)
    table(dest/'paired_results.csv',rows)
if __name__=='__main__':main()
