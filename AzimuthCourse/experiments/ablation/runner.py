"""Course-9 serial prediction. No reference or score imports."""
import os, sys, time, json, hashlib, subprocess
from pathlib import Path
from datetime import datetime, timezone
import cv2
import numpy as np
import torch
from training.evaluation.joint import (read, sha, arr, emit, evidence_digest, asset_path,
    configure_asset_root, unified_asset_files, resolve_bundle, Frontend, UnifiedV1,
    read_triplet, load_inputs, GeometryRefiner, resolve_policy, visual_fidelity, parameters)
from azimuth.contracts import project_root, validate_output_path

D, Z, G = [Path(os.environ[k]) for k in ('D','Z','G0')]
R = project_root()
P = D/'protocol_course9.json'
B = Z/'four_model_bundle.json'
ARMS = ('full obstacle_v5','world_constant only','raw only','seed only (Gate always uses seed)',
        'G0 diagnostic','zero mapping including rearm','no decoder; large rearm unavailable_by_design',
        'no upper search/rearm/abstention; guards on','no lower beam or sole recheck; retain intent',
        'stable_v4 instead of obstacle_v5','reuse A0 pre; no search')
clock = time.perf_counter


class Zero(torch.nn.Module):
    def forward(self, x):
        return x.new_zeros((*x.shape[:-1], 7))


def setup():
    validate_output_path(D/"unused-path-check")
    configure_asset_root(None)
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    cv2.setNumThreads(2)
    assert (torch.get_num_threads(),torch.get_num_interop_threads(),cv2.getNumThreads()) == (4,1,2)


def inputs(item):
    p = (R/item['path']).resolve()
    if not p.is_relative_to(R) or sha(p)!=item['sha256']:
        raise ValueError('cache')
    rec = torch.load(p, weights_only=True, map_location='cpu')
    m = rec['meta']
    tr = read_triplet(m['views'],m['furniture'],camera_ids=m['camera_ids'])
    x,c = load_inputs(tr)
    h = hashlib.sha256(x.numpy().tobytes()+c.numpy().tobytes()+json.dumps(tr.asset,sort_keys=True).encode()).hexdigest()
    return rec,tr,x,c,dict(case=m['case'],cache=item['sha256'],inputs=h,
        rgb=[hashlib.sha256(b).hexdigest() for b in tr.rgb_bytes],camera=hashlib.sha256(c.numpy().tobytes()).hexdigest(),
        furniture=hashlib.sha256(json.dumps(tr.asset,sort_keys=True).encode()).hexdigest())


def freeze():
    assert not P.exists()
    assert sha(Z/'handoff.json')=='1fbc2e7ec1c149fbdd2f6554d56eccb8eea0c0da6d3cdfc3ba89ddbfd010a133'
    for name,v in read(Z/'handoff.json')['files'].items():
        assert sha(Z/name)==v['sha256'],name
    assert sha(G)=='fe11d926b9446334dd8c49b0fc765c415bac00527a8d15c0c2c07127c92f57c0'
    assert sha(B)=='b48c0892e1e2a6f78a6053b0e354a26d77d69638a1523c0b3aa379948cb4b8a2'
    head=subprocess.check_output(['git','rev-parse','HEAD']).decode().strip()
    assert head=='9cfb067150da018856b0d61ea3e3a60b565087a3'
    roster=read(Z/'observations.json')
    ids=[inputs(x)[-1] for x in roster]
    assert len(set(x['case'] for x in ids))==len(ids)==48
    for i,x in enumerate(ids):
        old=read(Z/f'predictions/{i:03}.json')
        assert all(old[k]==x[k] for k in ('case','inputs','cache'))
    source={str(p):sha(p) for root in ['src','training','experiments/ablation','configs']
            for p in Path(root).rglob('*') if p.suffix in ('.py','.json')}
    emit(P,dict(status='FROZEN',utc=datetime.now(timezone.utc).isoformat(),head=head,source=source,
        handoff=sha(Z/'handoff.json'),bundle=sha(B),models=read(B)['models'],G0=sha(G),
        template=sha(R/'model/smplx/SMPLX_NEUTRAL.npz'),data=read(Z/'dataset.json')['validation'],
        cache=roster,ids=ids,arms=ARMS,unchanged='all except named delta vs A0; recompute from raw + visual_context',
        budgets=[resolve_policy(k).to_dict() for k in ('obstacle_v5','stable_v4')],
        traces='local, upper, probabilities, routes, mapping/IK, solver, visual, pre/post native pose mesh joints',
        scoring='decoder_dev.score unchanged, 48 paired, macro 36 SHA, family CAD appearance; pre/post strict action hand feet collisions, MPJPE22/55 world mm joints and wrist degrees, visual px, Gate active/all NLL Brier, finite seat L/R [-0.1,5] mm vs mesh pattern and absolute gap, unknown fails. A0 calls fixed subset. No tuning.',
        timing='wall s per stage including instrumentation excluding seal and evaluation, CPU 4/1/2',
        stop='identity or invalid/missing output blocks acceptance; preserve 48, repair implementation only; 4h'))
    P.with_suffix('.sha256').write_text(sha(P))
    print('FROZEN',sha(P),flush=True)


def validate(q):
    for s in ('pre','post'):
        for key,shape in dict(joints=(55,3),vertices=(10475,3),pose=(55,3),translation=(3,)).items():
            a=q[s+'_'+key]
            if a.shape!=shape or not np.isfinite(a).all():
                raise ValueError(key)


def predict(a, smoke=False):
    out=D/('smoke' if smoke else f'A{a}')
    out.mkdir()
    paths=resolve_bundle(B)
    fe=Frontend(unified_asset_files(),read(asset_path('unified.config'))['keypoint_confidence_min'],
                local_checkpoint=paths.pop('local_checkpoint'))
    if a in (1,2):
        fe.calibration_mode=ARMS[a].split()[0]
    if a==4:
        paths.update(gate_checkpoint=G,allow_diagnostic_checkpoint=True)
    m=UnifiedV1(**paths).eval().requires_grad_(False)
    policy=resolve_policy('stable_v4' if a==9 else 'obstacle_v5')
    solver=GeometryRefiner(m)
    if a==3:
        m.regress.seed_only=True
    if a==5:
        m.decoder.mapping=Zero()
    if a==6:
        m.skip_decoder=True
    if a==7:
        solver.skip_upper=True
    if a==8:
        m.skip_lower=True
    ticks={}
    def start(k):
        def begin(*args):
            ticks[k]=clock()
        return begin
    def end(k):
        def finish(*args):
            times[k]=times.get(k,0)+clock()-ticks[k]
            counts[k]=counts.get(k,0)+1
        return finish
    for k,module in [('regress',m.regress),('gate',m.gate.gate),('mapping',m.decoder.mapping),
                     ('decoder',m.decoder),*[(f'upper{i}',v) for i,v in enumerate(m.regress.regressors)]]:
        module.register_forward_pre_hook(start(k))
        module.register_forward_hook(end(k))
    roster=read(Z/'observations.json')[:1] if smoke else read(P)['cache']
    for i,item in enumerate(roster):
        times,counts={},{}
        start_t=clock()
        rec,tr,x,c,ids=inputs(item)
        if not smoke:
            assert ids==read(P)['ids'][i]
        t=clock()
        ev,details=fe.calibrate(tr,rec['observations'])
        times['local']=clock()-t
        n=len(m.decoder_stage_records)
        with torch.inference_mode():
            pre=m.predict_tensors(x,c,tr.asset,ev)
            mid=clock()
            primary=len(m.decoder_stage_records)-n
            post=solver.refine(pre,tr.asset,ev,policy=policy,visual_context=rec['visual_context'])
        times.update(first=mid-start_t,solver=clock()-mid)
        calls=m.decoder_stage_records[n:]
        assert len(calls)==counts.get('mapping',0)
        assert a!=6 or not calls
        assert a!=7 or len(calls)==primary
        assert a!=5 or all(not np.any(v['mapping_output_7d']) for v in calls)
        q={s+'_'+k:arr(pred[k]) for s,pred in [('pre',pre),('post',post)]
           for k in ['joints','vertices','translation','pose']}
        validate(q)
        if not smoke:
            with np.load(Z/f'predictions/{i:03}.npz') as old:
                for k in q:
                    if a==0 or (a>=7 and k.startswith('pre')):
                        assert q[k].tobytes()==old[k].tobytes(),(i,k)
        if a==8:
            for k in ('translation','pose'):
                assert np.array_equal(q['pre_'+k][:12],q['post_'+k][:12])
        upper=pre['trace']['diagnostic']['upper']
        if a==3:
            assert torch.equal(upper['seed_pose'],upper['final_pose']) and 'upper0' not in counts
        np.savez(out/f'{i:03}.npz',**q)
        emit(out/f'{i:03}.json',dict(**ids,times=times,counts=counts,local=details['calibrated'],
            evidence=evidence_digest(ev),upper=upper,gate=pre['trace']['gate']['sides'],
            primary=primary,calls=calls,solver=post['refiner_trace'],
            visual={s:visual_fidelity(q[s+'_joints'],q[s+'_vertices'],m,rec['visual_context']) for s in ('pre','post')}))
        if i%8==0: print(a,i,times,flush=True)
    emit(out/'seal.json',dict(arm=a,protocol=None if smoke else sha(P),gate=m.gate.gate.state_dict(),
         models=[fe.local_checkpoint_identity,m.regression_checkpoint_identity,m.gate_checkpoint_identity,m.decoder_checkpoint_identity],
         files={p.name:sha(p) for p in out.iterdir()}))


if __name__=='__main__':
    setup()
    for phase in sys.argv[1:]:
        if phase=='freeze':
            freeze()
        elif phase=='smoke':
            predict(0,True)
        else:
            assert sha(P)==P.with_suffix('.sha256').read_text()
            assert all(sha(Path(k))==v for k,v in read(P)['source'].items())
            predict(int(phase))
