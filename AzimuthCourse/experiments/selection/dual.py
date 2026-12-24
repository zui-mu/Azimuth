"""Serial research entry. P4 completes before the unchosen refinement starts."""
from .sweep import *
from azimuth.prediction.dual_regression import DualRegression, swap
from azimuth.solver.candidate_selection import measure, select
from azimuth.prediction.unified._core.geometry_pilot import parameters
from azimuth.prediction.unified._core.upper_model import ARM
from collections import Counter
def resident_bytes():
    import ctypes as ct
    if sys.platform != 'win32':
        import resource
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    class Counters(ct.Structure):
        _fields_ = [('cb',ct.c_ulong),('faults',ct.c_ulong),('peak',ct.c_size_t),
                    ('rss',ct.c_size_t),('extra',ct.c_size_t*6)]
    info = Counters()
    info.cb = ct.sizeof(info)
    if not ct.windll.psapi.GetProcessMemoryInfo(ct.c_void_p(-1),ct.byref(info),info.cb):
        raise OSError('RSS query failed')
    return info.rss


def tensor_pose(m,q,t):
    v,j=m.body(q,t)
    return dict(vertices=v,joints=j,pose=q,translation=t)


def stage_data(m, pred, args, asset):
    trace=pred['trace']
    shot=trace['diagnostic']['upper']
    t=shot['translation'][0]
    raw=trace['wrist']
    stages={'S2':shot['seed_pose'][0],'S3':args[0][0] if args else shot['final_pose'][0],
            'S5ik':raw['provisional_pose'][0] if raw else pred['pose']}
    if args:
        q,j,r,target,frame,spin,active=args
        for name,angle in [('zero',0*spin),('opposite',-spin)]:
            stages[name]=m.decoder.solve(q,j,r,target,frame,angle,active)[0][0]
    out={}
    for label,q in stages.items():
        for k,v in tensor_pose(m,q,t).items():
            out[label+'_'+k]=arr(v)
    return out


def load_pair():
    a,sa,fe=model(0)
    b,sb,_=model(1200)
    pair=DualRegression(a,b)
    return pair,fe,{'A':(a,sa),'B':(b,sb)}


@torch.inference_mode()
def run():
    setup()
    folder=D/'dual'
    folder.mkdir(exist_ok=True)
    pair,fe,models=load_pair()
    trace_all=[]
    calls=Counter()
    capture={}
    def hook(name):
        def fn(module,args,result):
            calls[name]+=1
            if name=='features':capture[name]=arr(result)
        return fn
    for k,(m,_) in models.items():
        m.regress.backbone.register_forward_hook(hook(k+'_backbone'))
        for j,h in enumerate(m.regress.regressors):h.register_forward_hook(hook(k+str(j)))
        m.decoder.register_forward_hook(hook(k+'_decoder'))
    views=[m for name,m in pair.a.regress.backbone.base.named_modules() if name.endswith('.view')]
    if views:views[0].register_forward_hook(hook('features'))
    solve=pair.b.decoder.solve
    def record(*args):
        capture['args']=args
        return solve(*args)
    for i in cfg['public']:
        key=f'{i:03}'
        path=folder/(key+'.json')
        if path.exists():
            saved=read(path)
            assert sha(folder/(key+'.npz'))==saved['hash']
            trace_all.append(saved)
            continue
        capture.clear()
        calls.clear()
        start=clock()
        before=fe.local_invocation_count
        x,c,asset,ev,vc=data(i,fe)
        assert fe.local_invocation_count-before==1
        loaded=clock()
        with swap(pair.b.decoder,'solve',record):
            initial,cache=pair.predict(x,c,asset,ev)
        preds=dict(zip('AB',initial))
        stop=clock()
        observed_calls=dict(calls)
        assert calls['A_backbone']==1 and calls['B_backbone']==0
        assert all(calls[k+str(j)]==1 for k in 'AB' for j in range(2))
        pre={k:measure(models[k][0],p,asset,p['trace']['route'],vc) for k,p in preds.items()}
        first,reason=select(pre['A'],pre['B'],'P4')
        order=[first,'AB'.replace(first,'')]
        pick=clock()
        posts,metrics,costs={},{},{}
        counts={}
        for k in order:
            m,solver=models[k]
            begin=clock()
            posts[k]=refine(solver,preds[k],asset,ev,vc)
            costs[k]=clock()-begin
            counts[k]=dict(calls)
        finish=clock()
        for k in order:
            metrics[k]=measure(models[k][0],posts[k],asset,preds[k]['trace']['route'],vc)
        choices={'P4':[first,reason]}
        for policy in ['P2','P3']:
            choices[policy]=select(metrics['A'],metrics['B'],policy)
        end=clock()
        rec=dict(index=i,choices=choices,calls=counts,pre=pre,post=metrics,
                 local_calls=1,backbone_shared=True,forward_counts=observed_calls,
                 p4_first=first,selection_order=order,
                 rss=resident_bytes(),shared_input=evidence_digest(ev),
                 seconds=dict(load=loaded-start,forward=stop-loaded,pre_check=pick-stop,
                    refine=costs,post_check=end-finish,P4=pick-start+costs[first],dual=end-start))
        tensors=dict(context=np.stack([arr(cache[j][0]) for j in range(2)]),
                     features=capture.get('features',np.array([])))
        for k in 'AB':
            m=models[k][0]
            p=preds[k]
            tr=p['trace']
            quality=metrics[k]
            rec[k]=dict(candidate_id=k,model_sha256=m.regression_checkpoint_identity['sha256'],
                        gate_route=tr['route'],gate=tr['gate']['sides'],solver=posts[k]['refiner_trace'],
                        decoder_target=tr['wrist'],rejection_reason={pol:r for pol,(winner,r) in choices.items() if winner!=k},
                        failed=bool(quality['constraint_violations']))
            with np.load(T/k/(key+'.npz')) as old:
                for name,v in pack(p,posts[k]).items():
                    assert np.array_equal(v,old[name]),(i,k,name)
            for name in ['seed_pose','final_pose']:
                tensors[k+'_'+name]=arr(tr['diagnostic']['upper'][name][0])
        tensors.update(stage_data(pair.b,preds['B'],capture.get('args'),asset))
        for side in range(2):
            with swap(pair.a.regress.regressors,str(side),pair.b.regress.regressors[side]):
                hybrid=pair.a.predict_tensors(x,c,asset,ev)
            for k in ['vertices','joints','pose','translation']:
                tensors['head'+str(side)+'_'+k]=arr(hybrid[k])
        np.savez(folder/(key+'.npz'),**tensors)
        rec['hash']=sha(folder/(key+'.npz'))
        emit(path,rec)
        trace_all.append(rec)
        print(i,choices,flush=True)
    emit(D/'candidate_execution_trace.json',trace_all)
    emit(folder/'seal.json',{p.name:sha(p) for p in folder.glob('[0-9]*')})
if __name__=='__main__':run()
