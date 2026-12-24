"""Continuous measurements are diagnostic only. SAT counts use solver geometry."""
from .sweep import *
from azimuth.solver.refiner.upper_refiner import Geometry,PATCHES
from azimuth.prediction.unified.frontend import local_cameras,group,POINT_NAMES
from training.evaluation.candidate_metrics import table
from scipy.spatial import cKDTree
from training.losses.arm_torso_clearance import _closest_barycentric
from collections import defaultdict


def gap(v,tri,ids):
    # Approximate unsigned vertex-to-surface gap; SAT, not this value, identifies collisions.
    p=v[ids]
    _,index=cKDTree(tri.mean(1)).query(p,k=8)
    _,valid,d=_closest_barycentric(torch.from_numpy(p[:,None]),torch.from_numpy(tri[index]))
    return float(d.masked_fill(~valid,float('inf')).min().sqrt()*1000)


def compare(a,b):
    return float(np.linalg.norm(np.asarray(a)-np.asarray(b),axis=-1).mean())


def cosine(a,b):
    return float(np.dot(a.flatten(),b.flatten())/max(1e-10,np.linalg.norm(a)*np.linalg.norm(b)))


def signals(i):
    job=jobs[i]
    tr=read_triplet(R/job['views'],R/job['furniture'])
    observations=read(R/job['observation'])['observations']
    fused=group(local_cameras(tr.records,{'world_from_furniture':tr.world.tolist()}),observations,POINT_NAMES)
    return dict(xy=np.array([r['xy'] for r in observations]),mask=np.array([r['valid'] for r in observations],bool),
        tri=np.array([x if ok else [0.,0.,0.] for x,ok in zip(fused['xyz_m'],fused['valid'])]),valid=np.array(fused['valid'],bool))


@torch.inference_mode()
def run():
    setup()
    assert (D/'sealed.json').exists()
    m,_,_=model(0)
    geom=Geometry(m)
    rows=[];collisions=[];signals_by_id={}
    posegroups=defaultdict(list)
    meta={x['sample_id']:x for x in read(L/'manifests/combined_development_v2.json')['rows']}
    ids=read(T/'score_ids.json')
    scores={(x['step'],x['stage'],x['i']):x for x in read(D/'scored.json') if x['step'] in (0,1200)}
    for i in cfg['public']:
        key=f'{i:03}'
        rec=read(D/'dual'/(key+'.json'))
        asset=read(R/jobs[i]['furniture'])
        route=rec['B']['gate_route']
        sig=signals(i)
        signals_by_id[i]=sig
        x=meta[ids[i]]
        posegroups[x['pose_sha256']].append(i)
        with np.load(D/'dual'/(key+'.npz')) as z,np.load(T/'B'/(key+'.npz')) as b:
            hits={}
            for name in ['S2','S3','S5ik','S6','S7','head0','head1','zero','opposite']:
                if name in ('zero','opposite') and name+'_pose' not in z:continue
                arrs,prefix=(b,{'S6':'pre','S7':'post'}[name]) if name in ('S6','S7') else (z,name)
                v,j,q,t=[arrs[prefix+'_'+k] for k in ('vertices','joints','pose','translation')]
                hands=geom.hand_stats(v,asset,route)
                parts={}
                torso=v[geom.regions['torso']]
                for side in ['left','right']:
                    h=hands[side]
                    centers=np.array([v[m.regions[side][p]].mean(0) for p in PATCHES])
                    normal=np.cross(centers[1]-centers[0],centers[2]-centers[0])
                    parts[side+'_normal']=(normal*(1 if side=='left' else -1)/max(1e-12,np.linalg.norm(normal))).tolist()
                    parts[side+'_thigh_gap']=h['thigh_gap_mm']
                    parts[side+'_thigh_semantic']=h['thigh_contact'].get('semantic_contact')
                    for part in ('forearm','hand'):
                        region=side+'_'+part
                        parts[region+'_gap_mm']=gap(v,torso,np.unique(geom.regions[region]))
                pairs={k:n for h in hands.values() for k,n in h['self_triangle_pairs'].items()}
                hits[name]=sum(pairs.values())
                rows.append(dict(i=i,stage=name,arm_centers_m=j[16:22].tolist(),q_rad=q[16:22].tolist(),root_m=t.tolist(),
                    swivel_command=rec['B']['decoder_target'].get('swivel'),route=route,pairs=pairs,
                    total=hits[name],**parts))
            collisions.append(dict(i=i,side=x['hand_side'],hand=x['hand_state'],first=next((k for k in ['S2','S3','S5ik','S6','S7'] if hits[k]),'none'),
                **{k:hits.get(k) for k in ['S2','S3','S5ik','S6','S7','head0','head1','zero','opposite']}))
    table(D/'stage_attribution.csv',rows)
    table(D/'collision_attribution.csv',collisions)
    appearance=[]
    for ix in posegroups.values():
        assert len(ix)==2
        ix.sort(key=lambda i:meta[ids[i]]['source_identity']=='supp')
        i,j=ix
        x,y=[meta[ids[k]] for k in ix]
        assert all(x[k]==y[k] for k in ('pose_sha256','mesh_sha256','cad_sha256','cameras_sha256','hand_side','hand_state','foot_state','rail_contact','thigh_contact'))
        reg=[read(R/jobs[k]['views']/'registration.json')['world_from_furniture'] for k in ix]
        assert np.array_equal(*reg)
        a,b=[signals_by_id[k] for k in ix]
        mask=a['mask']&b['mask']; valid=a['valid']&b['valid']
        rec=[read(D/'dual'/f'{k:03}.json') for k in ix]
        local=[read(T/'A'/f'{k:03}.json')['local'] for k in ix]
        hand_mask=np.logical_and(*[r['hand_valid'] for r in local])
        with np.load(D/'dual'/f'{i:03}.npz') as p,np.load(D/'dual'/f'{j:03}.npz') as q:
            for arm,n in [('A',0),('B',1200)]:
                def wrists(k):return [scores[n,'pre',k][s+'_wrist'] for s in ('left','right')]
                h=[v[arm] for v in rec]
                wrist_goal=[r['decoder_target'].get('goal') for r in h]
                record=dict(i=i,j=j,arm=arm,supp=y['source_identity']=='supp',appearance=[x['appearance_version'],y['appearance_version']],
                    same_registration=True,xy_px=compare(a['xy'][mask],b['xy'][mask]),valid2=int(mask.sum()),
                    fused_mm=1000*compare(a['tri'][valid],b['tri'][valid]),valid3=int(valid.sum()),
                    local_mm=1000*compare(*[np.array(r['hand_m'])[hand_mask] for r in local]),
                    cos_features=cosine(p['features'],q['features']) if p['features'].size else None,cos_ctx=cosine(p['context'],q['context']),
                    gate_flip=h[0]['gate_route']!=h[1]['gate_route'],
                    gate_delta=compare(*[[r['gate'][side]['probabilities'] for side in ('left','right')] for r in h]),
                    goal_mm=1000*compare(*wrist_goal) if all(w is not None for w in wrist_goal) else None,
                    wrist_base=np.mean(wrists(i)),wrist_variant=np.mean(wrists(j)))
                for name in ['S2','S3','pre','post']:
                    if name in ['S2','S3']:
                        joints=[m.body(torch.from_numpy(z['S2_pose' if name=='S2' else arm+'_final_pose']),torch.from_numpy(z['S2_translation']),mesh=False)[1].numpy() for z in (p,q)]
                    else:
                        joints=[np.load(T/arm/f'{k:03}.npz')[name+'_joints'] for k in ix]
                    for start,label in [(16,'shoulder'),(18,'elbow'),(20,'wrist')]:
                        record[name+'_'+label]=1000*compare(*[v[start:start+2] for v in joints])
                for field in ['strict','hands','action']:
                    record[field+'_flip']=scores[n,'post',i][field]!=scores[n,'post',j][field]
                appearance.append(record)
    table(D/'appearance_domain_analysis.csv',appearance)
if __name__=='__main__':run()
