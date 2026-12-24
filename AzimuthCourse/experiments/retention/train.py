"""One identity; disjoint phase directories, fixed paired draws."""
from experiments.transfer.replay import *
from training.models.pose_regression import TrainableUpperPose
from training.training_budget import attempt
from training.datasets.transfer import indices
from training.losses.retention import Retention,forward
from training.evaluation.upper_transfer import evaluate
from azimuth.prediction.unified._core.upper_model import _state_digest
from training.evaluation.candidate_metrics import table
import sqlite3,datetime,time,numpy as np

T=Path(os.environ['T'])
T1=Path(os.environ['T1'])
P=D/'protocol_course9t2.json'
seed=91223

def init():
    setup()
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    for root,h in zip((N,L,T,T1),('f9f2f7cf13a94bd30ee252cd384697093410a231f8984da9c09c0507aacffb99','42c42bb8434555cf8504286c59bca24d4c24bf0f55de2ca2b4b58b841182cafa','e86b073c4df7728790ee6a66f482486d186e8bf1977bf9adb0d4b93da45dd501','11dc96eae3549072964351c2c12700e35016a18443fa14545cbd7ce12feb7d78')):
        assert sha(root/'handoff.json')==h
    for k,h in read(T1/'handoff.json')['files'].items():assert sha(T1/k)==h
    for k,h in read(T/'protocol_course9t.json')['files'].items():assert sha(T/k)==h
    ck=T/'formal/1000.pt'
    assert sha(ck)=='fe29bc9d5a2c31bccdb90ef5245685f2a26a7d931e7f2dcec86c8fca10ade83b'
    init=torch.load(ck,weights_only=False)
    body=UnifiedV1().body.eval().requires_grad_(False)
    def make(data):
        m=TrainableUpperPose.from_regression_checkpoint(body,data,trainable=True).eval()
        m.states.requires_grad_(False)
        assert sum(p.numel() for p in m.parameters() if p.requires_grad)==23960
        return m
    streams=torch.load(T/'features.pt',weights_only=True)
    teacher=make(torch.load(resolve_bundle(B)['regression_checkpoint'],weights_only=False,map_location='cpu')).requires_grad_(False)
    with torch.no_grad():
        for pack in streams[:2]:
            q,j=forward(teacher,body,pack)
            assert (q-pack['baseline']).abs().max()<1e-5
            pack['teacher']=j
    ids=read(T/'dataset_manifest.json')
    rows=[[dict(x,numeric_pose_sha256=x['pose']) for x in ids if x['stream']==i] for i in range(3)]
    assert list(map(len,rows))==[531,180,108]
    for k in ('pose','family'):
        assert not ({r[k] for r in rows[0]+rows[1]} & {r[k] for r in rows[2]})
    refs=[]
    for a,b in zip(rows[1],read(L/'manifests/combined_train_v2.json')['rows'],strict=True):
        assert a['id']==b['sample_id'] and sha(R/b['mesh'])==b['mesh_sha256']
        refs.append(np.load(R/b['mesh'])['vertices'])
    obj=Retention(body,torch.tensor(np.stack(refs)).float())
    return make,init,body,streams,rows,obj

def batch(rows,streams,n):
    new,old=indices(rows,n,seed)
    return {k:torch.cat([streams[1][k][new],streams[0][k][old]]) for k in streams[1]},new,old

def probe():
    make,initial,body,streams,rows,obj=init()
    m=make(initial)
    records=[]
    for n in range(1,9):
        data,new,_=batch(rows,streams,n)
        terms,d=obj.terms(m,data,new,True)
        for i,head in enumerate(m.regressors):
            g=torch.stack([torch.cat([z.flatten() for z in torch.autograd.grad(v,list(head.parameters()),retain_graph=True)]) for v in terms])
            norm=g.norm(dim=1)
            cos=torch.nn.functional.normalize(g)@torch.nn.functional.normalize(g).T
            records.append(dict(batch=n,side=i,values=[v.item() for v in terms],norm=norm.tolist(),degrees=cos.clamp(-1,1).acos().rad2deg().tolist(),counts={k:float(d[k]) for k in ('valid','active','kept')}))
    print(np.mean([r['norm'] for r in records],0),records[0])
    emit(D/'gradient_diagnostics.json',records)
def train(freeze):
    make,initial,body,streams,rows,obj=init()
    files={p.as_posix():sha(p) for root in ['training','src','experiments/retention'] for p in Path(root).rglob('*.py')}
    mask=torch.tensor([x['source']=='development' for x in rows[2]])
    if freeze:
        assert not P.exists()
        emit(D/'authorization.json',dict(run_id=D.name,authorization_id='user-'+D.name,model_name='regression',max_real_updates=2428))
        emit(D/'dataset_manifest.json',sum(rows,[]))
        emit(P,dict(status='FROZEN',utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),run_id=D.name,source=files,
            schedule=dict(max_real_updates=2428,per_arm_cap=1214,planned=[12,300,2],stop='nonfinite or UTC 07:30; no retry'),
            init=sha(T/'formal/1000.pt'),teacher=sha(resolve_bundle(B)['regression_checkpoint']),models=read(B)['models'],
            split=sha(D/'dataset_manifest.json'),features=sha(T/'features.pt'),seed=seed,sampler='9T identical 16 legacy + 4 pairs per side',
            loss='paired_upper + .6 teacher + D only .35 clearance',details=sha(D/'loss_definition.md'),
            optimizer='regressors only AdamW lr .0001 constant wd .0001 clip4 CPU1',
            evaluation='0=B1000,100/200/300 all sealed public 108 pre/post obstacle_v5',
            selection='Admit only zero new self against A, no A original strict loss, max22 regression <=5mm vs A, post new>=33 and pre>=31. Rank by post strict then all appearance then pre then lower wrist then cost. If none rank exploratory by body failures + A original losses, then strict, then pre.'))
        P.with_suffix('.sha256').write_text(sha(P))
        return
    assert sha(P)==P.with_suffix('.sha256').read_text() and files==read(P)['source']
    curves=[];samples=[];scores=[];changes={};timings={}
    for arm in ('C','D'):
        tic=time.perf_counter()
        root=D/arm
        root.mkdir()
        for phase,start,end in [('short',0,12),('formal',0,300),('recovery',12,14)]:
            folder=root/phase
            folder.mkdir()
            m=make(initial)
            opt=torch.optim.AdamW(m.regressors.parameters(),lr=.0001,weight_decay=.0001)
            assert {id(p) for p in opt.param_groups[0]['params']}=={id(p) for p in m.parameters() if p.requires_grad}
            if start:
                state=torch.load(root/'formal/12.pt',weights_only=False)
                m.load_state_dict(state['model_state'])
                opt.load_state_dict(state['optimizer_state'])
            if phase=='formal':
                scores.append(dict(arm=arm,step=0,**evaluate(m,body,streams,mask)))
            with attempt('regression',P,folder,phase,end-start) as update:
                for n in range(start+1,end+1):
                    assert datetime.datetime.now(datetime.timezone.utc).isoformat()[:19]<'2026-12-24T07:30:00'
                    data,new,old=batch(rows,streams,n)
                    opt.zero_grad(set_to_none=True)
                    terms,info=obj.terms(m,data,new,arm=='D')
                    value=terms[0]+.6*terms[1]+.35*terms[2]
                    value.backward()
                    assert torch.isfinite(value) and all((p.grad is not None)==k.startswith('regressors.') for k,p in m.named_parameters())
                    norm=torch.nn.utils.clip_grad_norm_(m.regressors.parameters(),4.,error_if_nonfinite=True).item()
                    assert norm>0
                    update(opt)
                    curves.append(dict(arm=arm,phase=phase,step=n,grad=norm,clip=norm>4,loss=value.item(),base=terms[0].item(),teacher=terms[1].item(),geometry=terms[2].item(),valid=info.get('valid',0),**{k:float(info[k].detach()) for k in ['wrist','elbow','palm','angle','pair','kept']}))
                    samples.append(dict(arm=arm,phase=phase,step=n,public_indices=new,legacy_indices=old))
                    if n in (12,14) or n%100==0:
                        sd=m.state_dict()
                        diff={k:int((v!=initial['model_state'][k]).sum()) for k,v in sd.items()}
                        assert all(k.startswith('regressors.') for k,v in diff.items() if v)
                        digest=_state_digest(sd)
                        assert digest!=initial['model_state_sha256']
                        ck=dict(initial,model_state=sd,optimizer_state=opt.state_dict(),step=n,model_state_sha256=digest,phase=phase,arm=arm,protocol=sha(P),config_sha256=sha(P),finetuned_from=sha(T/'formal/1000.pt'),data_identity=sha(D/'dataset_manifest.json'))
                        path=folder/f'{n}.pt'
                        torch.save(ck,path)
                        assert _state_digest(torch.load(path,weights_only=False)['model_state'])==digest
                        if phase=='formal' and n%100==0:
                            scores.append(dict(arm=arm,step=n,**evaluate(m,body,streams,mask)))
                            changes[arm+str(n)]=diff
                        if phase=='formal' and n==12 or phase=='recovery':
                            other=torch.load(root/('short' if phase=='formal' else 'formal')/f'{n}.pt',weights_only=False)
                            assert digest==other['model_state_sha256']
                            for k,v in other['optimizer_state']['state'].items():
                                assert all(torch.equal(x,opt.state_dict()['state'][k][j]) for j,x in v.items())
                        print(arm,phase,n,norm,sha(path),flush=True)
            table(D/'training_curves.csv',curves)
            table(D/'sampling_statistics.csv',samples)
        timings[arm]=time.perf_counter()-tic
    table(D/'checkpoint_comparison.csv',scores)
    emit(D/'parameter_changes.json',changes)
    emit(D/'frozen_parameter_check.json',dict(non_head_changes=0,models=read(B)['models'],recovery_equal=True,train_s=timings))
    with sqlite3.connect(f'file:{D.parent.as_posix()}/.course-updates.sqlite?mode=ro',uri=True) as db:
        db.row_factory=sqlite3.Row
        emit(D/'budget_receipt.json',[dict(r) for r in db.execute('select * from attempts where run_id=?',(D.name,))])
if __name__=='__main__':
    if sys.argv[1]=='probe':probe()
    else:
        assert sys.argv[1] in ('freeze','train')
        train(sys.argv[1]=='freeze')
