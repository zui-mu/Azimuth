"""One-shot, ledger-bound fine tune. Never modifies a deployed asset."""
from .replay import *
from training.models.pose_regression import TrainableUpperPose
from training.training_budget import attempt,preflight
from training.datasets.transfer import indices
from training.losses.paired_upper import loss,forward
from training.evaluation.upper_transfer import evaluate
from azimuth.prediction.unified._core.upper_model import _state_digest
from collections import Counter
from experiments.ablation.scoring import table
import sqlite3,datetime,hashlib
from copy import deepcopy

P=D/'protocol_course9t.json'
SEED=91223
def main(freeze):
    setup()
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    paths=resolve_bundle(B)
    ck=paths['regression_checkpoint']
    initial=torch.load(ck,weights_only=False,map_location='cpu')
    body=UnifiedV1().body.eval().requires_grad_(False)
    def create():
        model=TrainableUpperPose.from_regression_checkpoint(body,initial,trainable=True).eval()
        model.states.requires_grad_(False)
        opt=torch.optim.AdamW(model.regressors.parameters(),lr=.0006,weight_decay=.0001)
        return model,opt
    model,opt=create()
    streams=torch.load(D/'features.pt',weights_only=True)
    ids=read(D/'dataset_manifest.json')
    rows=[[x for x in ids if x['stream']==i] for i in range(3)]
    for x in ids:x['numeric_pose_sha256']=x['pose']
    mask=torch.tensor([x['source']=='development' for x in rows[2]])
    assert mask.sum()==54
    def step(model,opt,n,update=None):
        new,old=indices(rows,n,SEED)
        data={k:torch.cat([streams[1][k][new],streams[0][k][old]]) for k in streams[1]}
        opt.zero_grad(set_to_none=True)
        value,parts=loss(model,body,data)
        value.backward()
        norm=torch.nn.utils.clip_grad_norm_(model.regressors.parameters(),4.,error_if_nonfinite=True)
        assert norm>0 and torch.isfinite(value)
        if update:update(opt)
        return dict(step=n,loss=value.item(),grad=norm.item(),clipped=norm.item()>4,**{k:v.item() for k,v in parts.items()}),dict(step=n,public_indices=new,legacy_indices=old)
    base=evaluate(model,body,streams,mask)
    probe,_=step(model,opt,1)
    for data in streams:
        with torch.no_grad():
            q,j=forward(model,body,data)
            assert (q-data['baseline']).abs().max()<1e-6 and (j-data['initial']).abs().max()<1e-6
    parameters={k:v.numel() for k,v in model.named_parameters() if v.requires_grad}
    sources={p.as_posix():sha(p) for root in ['training','experiments','src'] for p in Path(root).rglob('*.py')}
    files={k:sha(D/k) for k in ('dataset_manifest.json','dataset_split_audit.json','features.pt','inputs.json','score_ids.json','A_scores.json','optimization_decision.json')}
    if freeze:
        assert not P.exists()
        emit(D/'baseline_results.json',dict(local_probe=probe,regression_metrics=base,results='A_scores.json'))
        emit(P,dict(status='FROZEN',run_id=D.name,utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
            source=sources,files=files,models=read(B)['models'],config=sha(Path('configs/unified_manifest.json')),
            hypothesis='paired arm FK supervision reduces Workbench wrist drift and adds strict passes',
            architecture='TrainableUpperPose two 174-64-12 regressors using frozen seed & contexts; freeze states and backbone',
            trainable=parameters,frozen={k:v.numel() for k,v in model.named_parameters() if not v.requires_grad},
            schedule=dict(max_real_updates=1214,short=12,formal=1200,recovery=2,save_every=100),
            optimizer='fresh AdamW lr .0006 betas .9 .999 eps 1e-8 wd .0001 clip4; short and formal restart at 900; recovery from formal12',
            seed=SEED,sampling='16 uniform legacy531 w/o replacement + 4 pairs each hand, seed+step SeedSequence',
            loss='(W+.45E+.5M+12Q+.12P)/20; W E MCP(25 31 40 46) mean L2 mm, Q arm axis-angle vector distance rad, P paired error difference at wrists/elbows mm; finite targets, Local masks preserved',
            selection='lowest .7 new + .3 known dev W+.45E+.5M per 100 steps; tie earlier. best learned only. require >=5% proxy reduction and >=3 net new post strict/54 across >=2 families, no original or supplement strict losses, no new action/hand/feet/collision/body failures, max per-case post MPJPE22 increase <=5 mm, new mean nonworse',
            evaluation='48 original + 18 supplements + 54 new paired, obstacle_v5 exact [5,12,24,48] unchanged. CPU 4 threads inference, 1 train. stop nonfinite, deadline 2026-12-24T00:24:00Z',
            split='see dataset_manifest; old 531 bed bench chairs + public 90 paired train, 54 paired dev; legacy48 protection only'))
        P.with_suffix('.sha256').write_text(sha(P))
        emit(D/'authorization.json',dict(run_id=D.name,authorization_id='user-'+D.name,model_name='regression',max_real_updates=1214))
        print(base,probe,sum(parameters.values()),sha(P))
        return
    protocol=read(P)
    assert protocol['files']==files and protocol['source']==sources and sha(P)==P.with_suffix('.sha256').read_text()
    curves=[];scores=[dict(step=0,**base)];samples=[]
    for phase,start,end in [('short',0,12),('formal',0,1200),('recovery',12,14)]:
        folder=D/phase
        folder.mkdir()
        model,opt=create()
        if start:
            resume=torch.load(D/'formal/12.pt',weights_only=False)
            model.load_state_dict(resume['model_state'])
            opt.load_state_dict(resume['optimizer_state'])
        with attempt('regression',P,folder,phase,end-start) as update:
            for n in range(start+1,end+1):
                assert datetime.datetime.now(datetime.timezone.utc).isoformat()[:19]<'2026-12-24T00:24:00'
                record,sample=step(model,opt,n,update)
                curves.append(dict(phase=phase,**record))
                samples.append(dict(phase=phase,**sample))
                if n in (12,14) or n%100==0:
                    state=model.state_dict()
                    assert all(torch.equal(v,initial['model_state'][k]) for k,v in state.items() if not k.startswith('regressors.'))
                    digest=_state_digest(state)
                    assert digest!=initial['model_state_sha256']
                    path=folder/f'{n}.pt'
                    payload={k:initial[k] for k in ('schema','variant','model_version','initializer','parameter_counts','output_stats_sha256','model_class','shared_inference_network')}
                    payload.update(model_state=state,optimizer_state=opt.state_dict(),step=n,protocol=sha(P),seed=SEED,
                        model_state_sha256=digest,data_identity=files['dataset_manifest.json'],config_sha256=sha(P),finetuned_from=sha(ck),phase=phase)
                    torch.save(payload,path)
                    loaded=torch.load(path,weights_only=False)
                    assert _state_digest(loaded['model_state'])==digest
                    if phase=='formal' and n%100==0:
                        scores.append(dict(step=n,**evaluate(model,body,streams,mask)))
                        print(n,scores[-1]['cost'],flush=True)
                    if phase=='short':
                        print('short',record,flush=True)
                    if phase=='formal' and n==12 or phase=='recovery':
                        other=torch.load(D/('short' if phase=='formal' else 'formal')/f'{n}.pt',weights_only=False)
                        assert other['model_state_sha256']==digest
                        for k,values in other['optimizer_state']['state'].items():
                            assert all(torch.equal(v,loaded['optimizer_state']['state'][k][key]) for key,v in values.items())
        table('training_curves',curves)
        table('sampling_statistics',samples)
        table('checkpoint_comparison',scores)
    best=min(scores[1:],key=lambda x:x['cost'])
    for key,n in [('best',best['step']),('last',1200)]:
        p=D/'formal'/f'{n}.pt'
        payload=torch.load(p,weights_only=False)
        payload['selected_step']=best['step']
        torch.save(payload,D/'formal'/f'{key}.pt')
    state=torch.load(D/'formal/best.pt',weights_only=False)['model_state']
    changes={k:int((v!=initial['model_state'][k]).sum()) for k,v in state.items()}
    emit(D/'parameter_changes.json',changes)
    emit(D/'frozen_parameter_check.json',dict(backbone_and_states=all(not v for k,v in changes.items() if k not in parameters),other_models=read(B)['models']))
    emit(D/'gradient_summary.json',dict(max=max(v['grad'] for v in curves),clipped=sum(v['clipped'] for v in curves)))
    with sqlite3.connect(f'file:{D.parent.as_posix()}/.course-updates.sqlite?mode=ro',uri=True) as db:
        db.row_factory=sqlite3.Row
        receipt=[dict(v) for v in db.execute('SELECT * FROM attempts WHERE run_id=?',(D.name,))]
    emit(D/'budget_receipt.json',receipt)
    emit(D/'training_summary.json',dict(best=best,base=base,changed=sum(changes.values()),initial=initial['model_state_sha256'],final=_state_digest(state),
        updates=sum(r['committed_updates'] for r in receipt),recovery_match=True,best_sha=sha(D/'formal/best.pt'),
        hashes={p.name:sha(p) for p in (D/'formal').glob('*.pt')},coverage=Counter(rows[1][i]['source'] for s in samples if s['phase']=='formal' for i in s['public_indices'])))
if __name__=='__main__':
    assert sys.argv[1] in ('freeze','train')
    main(sys.argv[1]=='freeze')
