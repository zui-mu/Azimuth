"""Only read public runtime inputs. No scoring in this process."""
from .protocol import *
import numpy as np
P=D/'protocol_course9t1.json'
assert sha(P)==P.with_suffix('.sha256').read_text()
cfg=read(P)
assert sha(T/'inputs.json')==cfg['inputs']
jobs=read(T/'inputs.json')
def model(n):
    paths=resolve_bundle(B)
    ck=paths.pop('local_checkpoint')
    if n:
        name=f'{n}.pt'
        paths['regression_checkpoint']=T/'formal'/name
        assert sha(paths['regression_checkpoint'])==cfg['checkpoints'][name]
    m=UnifiedV1(**paths).eval().requires_grad_(False)
    assert m.regression_checkpoint_identity['sha256']==sha(paths['regression_checkpoint'])
    return m,GeometryRefiner(m),Frontend(unified_asset_files(),read(asset_path('unified.config'))['keypoint_confidence_min'],local_checkpoint=ck)

def data(i,fe):
    r=jobs[i]
    path=R/r['views']
    assert all(sha(path/k)==v for k,v in r['image_sha256'].items())
    for k,h in [(R/r['observation'],'observation_sha256'),(R/r['furniture'],'cad_sha256'),(path/'registration.json','registration_sha256'),(path/'cameras.json','cameras_sha256')]:
        assert sha(k)==r[h]
    rec=read(R/r['observation'])
    tr=read_triplet(path,R/r['furniture'])
    x,c=load_inputs(tr)
    ev,details=fe.calibrate(tr,rec['observations'])
    assert evidence_digest(ev)==read(T/'A'/f'{i:03}.json')['evidence']
    return x,c,tr.asset,ev,rec['visual_context']

def refine(solver,pre,asset,ev,vc):
    return solver.refine(pre,asset,ev,policy=resolve_policy('obstacle_v5'),visual_context=vc)
def pack(pre,post):
    q={s+'_'+k:arr(pred[k]) for s,pred in [('pre',pre),('post',post)] for k in ('joints','vertices','translation','pose')}
    validate(q)
    return q

@torch.inference_mode()
def run():
    setup()
    for n in range(100,1200,100):
        folder=D/str(n)
        folder.mkdir(exist_ok=True)
        m,solver,fe=model(n)
        for i in cfg['public']:
            key=f'{i:03}'
            if (folder/(key+'.json')).exists():
                assert sha(folder/(key+'.npz'))==read(folder/(key+'.json'))['pose_hash']
                continue
            t=clock()
            x,c,asset,ev,vc=data(i,fe)
            pre=m.predict_tensors(x,c,asset,ev)
            mid=clock()
            post=refine(solver,pre,asset,ev,vc)
            end=clock()
            q=pack(pre,post)
            np.savez(folder/(key+'.npz'),**q)
            emit(folder/(key+'.json'),dict(models=m.regression_checkpoint_identity['sha256'],pose_hash=sha(folder/(key+'.npz')),
                gate=pre['trace']['gate']['sides'],solver=post['refiner_trace'],pre_s=mid-t,post_s=end-mid,
                visual={s:visual_fidelity(q[s+'_joints'],q[s+'_vertices'],m,vc) for s in ('pre','post')}))
        emit(folder/'seal.json',{p.name:sha(p) for p in folder.glob('[0-9]*')})
        print(n,datetime.now(timezone.utc),flush=True)
if __name__=='__main__':run()
