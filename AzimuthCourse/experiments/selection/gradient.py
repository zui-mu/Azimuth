"""No optimizer. Attribute gradients on training data and inspect sealed development failures."""
from .sweep import *
from training.models.pose_regression import TrainableUpperPose
from training.losses.paired_upper import forward,errors,loss
from training.losses.arm_torso_clearance import ArmTorsoClearance
from training.datasets.transfer import indices
from azimuth.solver.refiner.upper_refiner import Geometry
from azimuth.prediction.unified._core.contact_model import contact_geometry_inputs
import csv,math


def norm(v):
    return float(v.detach().norm())


def angle(a,b):
    if norm(a)*norm(b)<1e-12:return None
    return math.degrees(math.acos(float(torch.nn.functional.cosine_similarity(a,b,dim=0).clamp(-1,1))))


def grad(y,params):
    g=torch.autograd.grad(y,params,retain_graph=True,allow_unused=True)
    z=torch.cat([torch.zeros_like(p).flatten() if v is None else v.flatten() for v,p in zip(g,params)])
    assert z.isfinite().all()
    return z


def main():
    setup()
    torch.set_num_threads(1)
    assert (D/'sealed.json').exists()
    source=read(T/'dataset_manifest.json')
    rows=[[dict(x,numeric_pose_sha256=x['pose']) for x in source if x['stream']==k] for k in range(3)]
    dev=read(L/'manifests/combined_development_v2.json')['rows']
    train=read(L/'manifests/combined_train_v2.json')['rows']
    packs=torch.load(T/'features.pt',weights_only=True)
    summary={}
    curves=list(csv.DictReader(open(T/'training_curves.csv',encoding='utf-8-sig')))
    summary['clip']=dict(count=sum(float(r['grad'])>4 for r in curves),norm_percentiles=np.percentile([float(r['grad']) for r in curves],[0,50,95,100]))
    for step in [0,1200]:
        m,_,fe=model(step)
        net=m.regress
        net.regressors.requires_grad_(True)
        params=list(net.regressors.parameters())
        new,old=indices(rows,1,91223)
        batch={k:torch.cat([packs[1][k][new],packs[0][k][old]]) for k in packs[1]}
        value,parts=loss(net,m.body,batch)
        z=grad(value,params)
        assert step or abs(norm(z)-float(curves[0]['grad']))<.002
        grads={}
        for k,weight in zip(['wrist','elbow','palm','angle','pair'],[1,.45,.5,12,.12]):
            grads[k]=grad(parts[k]*weight/20,params)
        for subset,ex in zip(['legacy','mixed'],packs[:2]):
            metrics,e=errors(net,m.body,ex)
            cost=(metrics['wrist']+.45*metrics['elbow']+.5*metrics['palm']+12*metrics['angle'])/20
            grads[subset]=grad(cost.mean(),params)
            if subset=='mixed':
                for field in ['hand_side','hand_state','family_id','source_identity']:
                    for val in sorted({x[field] for x in train}):
                        group=[i for i,x in enumerate(train) if x[field]==val]
                        grads[val]=grad(cost[group].mean(),params)
        summary[step]=dict(batch_norm=norm(z),clipped=min(4,norm(z)),left_norm=norm(z[:11980]),right_norm=norm(z[11980:]),
          gradient_norms={k:norm(v) for k,v in grads.items()},
          angles={k:{j:angle(v,w) for j,w in grads.items()} for k,v in grads.items()})
    geom=Geometry(m)
    clearance=ArmTorsoClearance(m.body)
    scored=read(D/'scored.json')
    failed={x['i'] for x in scored if x['step']==1200 and not x['body_clear']}
    samples=[]
    ids=read(T/'score_ids.json')
    for idx,r in enumerate(dev):
        if r['hand_state']!='thigh':continue
        i=ids.index(r['sample_id'])
        assert rows[2][idx]['pose']==r['pose_sha256']
        data_row={k:v[idx:idx+1] for k,v in packs[2].items()}
        q,_=forward(net,m.body,data_row)
        t=data_row['t']
        gt=m.body(data_row['target'][0],torch.from_numpy(np.load(R/r['pose'])['transl'].reshape(3)).float())[0]
        x,c,asset,ev,vc=data(i,fe)
        route=read(D/'dual'/f'{i:03}.json')['B']['gate_route']
        _,_,support=contact_geometry_inputs(asset,1,x.device)
        # Keep frozen route; gradients flow only through continuous geometry.
        refined,_=m._arm_forward(q,t,support,ev,asset,route)
        original=errors(net,m.body,data_row)[0]
        old_grad=grad((original['wrist']+.45*original['elbow']+.5*original['palm']+12*original['angle']).mean()/20,params)
        for label,pose in [('S3',q),('S6',refined)]:
            v=m.body(pose[0],t[0])[0]
            state=torch.tensor([route])
            def counts(mesh):
                return sum(sum(geom.hip_free(mesh.detach().numpy(),side).values()) for side in range(2))
            val,details=clearance(v[None],gt[None],state)
            g=grad(val,params)
            direction=torch.autograd.grad(val,pose,retain_graph=True)[0]
            # Pure pose-space directional probe, never mutates parameters.
            with torch.no_grad():
                trial=pose.clone()
                dq=direction[:,[16,17,18,19,20,21]]
                trial[:,[16,17,18,19,20,21]]-=.02*dq/dq.norm().clamp_min(1e-12)
                after=m.body(trial[0],t[0])[0]
                lower=clearance(after[None],gt[None],state)[0]
                samples.append(dict(i=i,stage=label,side=r['hand_side'],post_failed=i in failed,hits=counts(v),loss=val.item(),
                    left=norm(g[:11980]),right=norm(g[11980:]),position=norm(old_grad),angle=angle(g,old_grad),
                    trial_loss=lower.item(),trial_hits=counts(after),
                    drift_mm=float((v.detach()-torch.from_numpy(np.load(T/'B'/f'{i:03}.npz')['pre_vertices'])).norm(dim=-1).max()*1000)))
    summary['samples']=samples
    summary['updates']=0
    emit(D/'gradient_diagnostics.json',summary)
if __name__=='__main__':main()
