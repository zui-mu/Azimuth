"""Reuse 9T.1 public jobs/feature checks in read-only mode. D=9T.1, DEST=new run."""
from experiments.selection.sweep import *

dest=Path(os.environ['DEST'])
assert dest!=D and dest.name.startswith('course9t2-')
names={a+str(n):dest/a/'formal'/f'{n}.pt' for n in (100,200,300) for a in 'CD'}

@torch.inference_mode()
def run():
    setup()
    assert sum(x['committed_updates'] for x in read(dest/'budget_receipt.json'))==628
    for name,path in names.items():
        folder=dest/name
        folder.mkdir(exist_ok=True)
        digest=sha(path)
        assert digest in (dest/'train.log').read_text()
        paths=resolve_bundle(B)
        local=paths.pop('local_checkpoint')
        paths['regression_checkpoint']=path
        m=UnifiedV1(**paths).eval().requires_grad_(False)
        assert m.regression_checkpoint_identity['sha256']==digest
        solver=GeometryRefiner(m)
        fe=Frontend(unified_asset_files(),read(asset_path('unified.config'))['keypoint_confidence_min'],local_checkpoint=local)
        for i in cfg['public']:
            key=f'{i:03}'
            log=folder/(key+'.json')
            file=folder/(key+'.npz')
            if log.exists():
                assert read(log)['models']==digest and sha(file)==read(log)['pose_hash']
                continue
            t=clock()
            x,c,asset,ev,vc=data(i,fe)
            pre=m.predict_tensors(x,c,asset,ev)
            mid=clock()
            post=refine(solver,pre,asset,ev,vc)
            end=clock()
            q=pack(pre,post)
            np.savez(file,**q)
            emit(log,dict(models=digest,pose_hash=sha(file),gate=pre['trace']['gate']['sides'],
                solver=post['refiner_trace'],pre_s=mid-t,post_s=end-mid,
                visual={s:visual_fidelity(q[s+'_joints'],q[s+'_vertices'],m,vc) for s in ('pre','post')}))
        emit(folder/'seal.json',{p.name:sha(p) for p in folder.glob('[0-9]*')})
        print(name,datetime.now(timezone.utc),flush=True)
if __name__=='__main__':run()
