"""Serial Course-9T public replay. Scoring uses a separate executable."""
from experiments.ablation.runner import (setup, inputs, read, sha, emit, B, R, Z, D, Frontend,
    asset_path, unified_asset_files, resolve_bundle, UnifiedV1, GeometryRefiner, resolve_policy,
    arr, validate, visual_fidelity, evidence_digest, read_triplet, load_inputs, clock)
import torch,sys,os
from pathlib import Path

L=Path(os.environ['DATA'])
N=Path(os.environ['OLD'])

def prepare():
    for folder,sig in zip((Z,N,L),('1fbc2e7ec1c149fbdd2f6554d56eccb8eea0c0da6d3cdfc3ba89ddbfd010a133',
        'f9f2f7cf13a94bd30ee252cd384697093410a231f8984da9c09c0507aacffb99',
        '42c42bb8434555cf8504286c59bca24d4c24bf0f55de2ca2b4b58b841182cafa')):
        assert sha(folder/'handoff.json')==sig
        h=read(folder/'handoff.json')
        for name,value in h.get('source',{}).items():
            assert sha(Path(name))==value
        if folder!=L:
            assert all(sha(folder/k)==(v["sha256"] if isinstance(v,dict) else v) for k,v in h['files'].items())
    h=read(L/'handoff.json')['files']
    for k in ('inventory_development','combined_train_v2','combined_development_v2','local_train','local_development'):
        path='manifests/'+k+'.json'
        assert sha(L/path)==h[path]
    rows=read(L/'manifests/inventory_development.json')['rows']
    old={r['sample_id']:r for r in rows if r['source_identity']=='original'}
    selected=[old[x['case']] for x in read(N/'protocol_course9.json')['ids']]
    selected.extend(x for x in rows if x['source_identity']!='original' and x['access_role']=='development')
    assert len(selected)==120
    emit(D/'score_ids.json',[r['sample_id'] for r in selected])
    emit(D/'inputs.json',[{k:x[k] for k in ('views','furniture','observation','observation_sha256','cad_sha256','cameras_sha256','registration_sha256','image_sha256')} for x in selected])

@torch.inference_mode()
def run(arm):
    setup()
    paths=resolve_bundle(B)
    ck=paths.pop('local_checkpoint')
    if arm=='B':
        paths['regression_checkpoint']=D/'formal/best.pt'
        assert sha(paths['regression_checkpoint'])==read(D/'training_summary.json')['best_sha']
    fe=Frontend(unified_asset_files(),read(asset_path('unified.config'))['keypoint_confidence_min'],local_checkpoint=ck)
    m=UnifiedV1(**paths).eval().requires_grad_(False)
    solver=GeometryRefiner(m)
    folder=D/arm
    folder.mkdir(exist_ok=True)
    models=[v['sha256'] for v in (fe.local_checkpoint_identity,m.regression_checkpoint_identity,m.gate_checkpoint_identity,m.decoder_checkpoint_identity)]
    assert models==[sha(ck),sha(paths['regression_checkpoint'])]+[read(B)['models'][k]['sha256'] for k in ('gate','decoder')]
    for i,r in enumerate(read(D/'inputs.json')):
        p=folder/f'{i:03}'
        if p.with_suffix('.json').exists():
            done=read(p.with_suffix('.json'))
            assert done['models']==models and done['pose_hash']==sha(p.with_suffix('.npz'))
            continue
        t=clock()
        path=R/r['views']
        assert sha(R/r['furniture'])==r['cad_sha256'] and sha(R/r['observation'])==r['observation_sha256']
        assert sha(path/'cameras.json')==r['cameras_sha256'] and sha(path/'registration.json')==r['registration_sha256']
        assert all(sha(path/k)==v for k,v in r['image_sha256'].items())
        rec=read(R/r['observation'])
        tr=read_triplet(path,R/r['furniture'])
        x,c=load_inputs(tr)
        ev,details=fe.calibrate(tr,rec['observations'])
        pre=m.predict_tensors(x,c,tr.asset,ev)
        mid=clock()
        post=solver.refine(pre,tr.asset,ev,policy=resolve_policy('obstacle_v5'),visual_context=rec['visual_context'])
        end=clock()
        q={s+'_'+k:arr(pred[k]) for s,pred in [('pre',pre),('post',post)] for k in ('joints','vertices','translation','pose')}
        validate(q)
        import numpy as np
        if i<48 and arm=='A':
            with np.load(Z/f'predictions/{i:03}.npz') as old:
                assert all(q[k].tobytes()==old[k].tobytes() for k in q),i
        np.savez(p.with_suffix('.npz'),**q)
        emit(p.with_suffix('.json'),dict(models=models,pose_hash=sha(p.with_suffix('.npz')),local=details['calibrated'],
            evidence=evidence_digest(ev),gate=pre['trace']['gate']['sides'],solver=post['refiner_trace'],
            pre_s=mid-t,post_s=end-t,visual={s:visual_fidelity(q[s+'_joints'],q[s+'_vertices'],m,rec['visual_context']) for s in ('pre','post')}))
        if i%10==0:print(arm,i,end-t,flush=True)
    emit(folder/'seal.json',dict(models=models,inputs=sha(D/'inputs.json'),files={p.name:sha(p) for p in folder.glob('[0-9]*')}))

if __name__=='__main__':
    if sys.argv[1]=='prepare':prepare()
    else:run(sys.argv[1])
