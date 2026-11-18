"""Full-body continuation with matched surface and geometry objectives."""
import argparse
from itertools import combinations
from pathlib import Path
import sys
from time import perf_counter
import torch
import torch.nn.functional as F

S=Path(__file__).resolve().parent
sys.path.insert(0,str(S.with_name('full_body_pose_study')))
import full_body as base
from azimuth.training.mesh_training import MeshTraining

SEED=20261128
MARGIN=.00035

def sole_heights(mesh,vertices):
    return torch.stack([torch.minimum(
        vertices.index_select(1,getattr(mesh,f'{side}_heel'))[...,2].amin(1),
        vertices.index_select(1,getattr(mesh,f'{side}_forefoot'))[...,2].amin(1))-mesh.floor_z
        for side in ('left','right')],1)

def geometry_terms(mesh,predicted,reference):
    terms=mesh.losses(predicted,reference)
    height=F.smooth_l1_loss(sole_heights(mesh,predicted)/.015,sole_heights(mesh,reference).detach()/.015,beta=.5)
    low,high=mesh.chair_boxes.unbind(1)
    points=predicted[:,:,None,:]
    depth=torch.minimum(points-low+MARGIN,high-points+MARGIN).amin(-1).amax(1).relu()
    chair=(depth/.01).square().sum(-1).mean()
    ground=((mesh.floor_z+MARGIN-predicted[...,2].amin(1)).relu()/.01).square().mean()
    return dict(surface=terms['mesh'],height=height,seat=terms['seat_contact'],chair=chair,ground=ground)

def eligible(metrics,baseline):
    return (metrics['body22_mm']<=baseline['body22_mm']+2 and
        metrics['lower_mm']<=baseline['lower_mm']+2 and
        metrics['height_mae_mm']<=baseline['height_mae_mm']+2 and
        metrics['lift_binary_accuracy']>=baseline['lift_binary_accuracy']-.05)

def rank(metrics):
    return (metrics['chair_cases']+metrics['floor_cases'],metrics['height_mae_mm'],metrics['body22_mm'])

@torch.no_grad()
def evaluate(body,chair,mesh,data,model,normal,export=None,wrong=False):
    reference_vertices=mesh.vertices(data.q,data.t)
    reference_heights=sole_heights(mesh,reference_vertices)
    results={};aggregate={}
    for look,style in enumerate(base.STYLES):
        index=torch.arange(len(data.rows))
        if wrong:index=index.reshape(-1,6).roll(1,1).flatten()
        q,t,_=base.decode(model,data.tokens[index,look,:3],normal)
        joints=base.shared.reconstruct_joints(body,q,t)
        heights=sole_heights(mesh,mesh.vertices(q,t))
        measure=base.metrics(joints,data.joints)
        measure.update(height_mae_mm=(heights-reference_heights).abs().mean().item()*1000,
            lift_binary_accuracy=((heights>.008)==(reference_heights>.008)).float().mean().item())
        geometry=base.shared.full_mesh_checks(body,chair,q,t)
        measure.update(chair_cases=geometry['chair_cases'],floor_cases=geometry['floor_cases'])
        actions={}
        for action in ('base','left','right','reach','lean','combined'):
            mask=torch.tensor([r['action']==action for r in data.rows])
            actions[action]=dict(**base.metrics(joints[mask],data.joints[mask]),
                height_mae_mm=(heights[mask]-reference_heights[mask]).abs().mean().item()*1000,
                lift_binary_accuracy=((heights[mask]>.008)==(reference_heights[mask]>.008)).float().mean().item())
        results[style]=dict(metrics=measure,per_action=actions,geometry=geometry,
            ids=[r['id'] for r in data.rows],height_mm=(heights*1000).tolist(),reference_height_mm=(reference_heights*1000).tolist())
        if export is not None:
            export.mkdir(parents=True,exist_ok=True)
            torch.save(dict(q=q,t=t),export/f'{style}_predictions.pt')
    for key in results[base.STYLES[0]]['metrics']:
        values=[r['metrics'][key] for r in results.values()]
        aggregate[key]=sum(values) if key.endswith('_cases') else sum(values)/len(values)
    return dict(aggregate=aggregate,styles=results)

def checkpoint(folder,model,normal,step,name):
    torch.save(dict(state={k:v.detach().clone() for k,v in model.state_dict().items()},normal=normal,
        input_features=2384,step=step),folder/name)

def train(args):
    started=perf_counter()
    out=S/'results';out.mkdir(parents=True,exist_ok=False)
    body,chair,locator=base.runtime()
    mesh=MeshTraining(body,chair)
    train=base.load('train',body,locator,True);val=base.load('val',body,locator,True)
    source,normal=base.saved_model(True)
    with torch.no_grad():reference=mesh.vertices(train.q,train.t)
    baseline=evaluate(body,chair,mesh,val,source,normal)
    base.write(out/'source_validation.json',baseline)
    files=[*train.files,*val.files,Path(__file__),S/'protocol.md',base.S/'full_body.py',
        base.ENCODER,base.LOWER_ENCODER,base.S/'results/train_lower/weights.pt',
        S.parents[2]/'code/azimuth/training/mesh_training.py',S.parents[2]/'model/chair.json',
        *(base.S/'references'/n for n in ('examples_train.json','examples_dev.json'))]
    base.write(out/'development_sha256.json',base.shared.shared.signature(S.parents[2],files))
    triples=torch.tensor(list(combinations(range(6),3)))
    decisions={}
    for mode,strength in (('surface',0.),('geometry',1.)):
        folder=out/mode;folder.mkdir()
        torch.manual_seed(SEED);rng=torch.Generator().manual_seed(SEED+1)
        model,_=base.saved_model(True);model.train()
        optimizer=torch.optim.AdamW(model.parameters(),lr=.0003,weight_decay=.003)
        best=baseline['aggregate'];selected_step=0
        checkpoint(folder,model,normal,0,'weights.pt')
        history=[]
        for step in range(1,args.steps+1):
            ix=torch.randint(len(train.rows),(6,),generator=rng)
            look=(torch.arange(6)%2)[torch.randperm(6,generator=rng)]
            triple=triples[torch.randint(len(triples),(6,),generator=rng)]
            loss=base.losses(body,train,ix,look,triple,model,normal)
            q,t,_=base.decode(model,train.tokens[ix[:,None],look[:,None],triple],normal)
            terms=geometry_terms(mesh,mesh.vertices(q,t),reference[ix])
            loss=loss+.25*terms['surface']+.2*terms['height']+.1*terms['seat']+strength*(.6*terms['chair']+.8*terms['ground'])
            optimizer.zero_grad(set_to_none=True);loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True);optimizer.step()
            if step%100==0 or step==args.steps:
                model.eval();result=evaluate(body,chair,mesh,val,model,normal)
                summary=result['aggregate'];accepted=eligible(summary,baseline['aggregate'])
                row=dict(step=step,loss=loss.item(),geometry_terms={k:v.item() for k,v in terms.items()},validation=summary,eligible=accepted)
                history.append(row);print(mode,row,flush=True)
                if accepted and rank(summary)<rank(best):
                    best=summary;selected_step=step
                    checkpoint(folder,model,normal,step,'weights.pt')
                    base.write(folder/'selected_validation.json',result)
                checkpoint(folder,model,normal,step,'weights_last.pt')
                torch.save(dict(step=step,state=model.state_dict(),optimizer=optimizer.state_dict(),
                    rng_state=rng.get_state(),history=history),folder/'training_state.pt')
                base.write(folder/'history.json',history)
                model.train()
        if selected_step==0:base.write(folder/'selected_validation.json',baseline)
        meta=dict(seed=SEED,steps=args.steps,strength=strength,selected_step=selected_step,selected_metrics=best,
            weights_sha256=base.shared.lift.digest(folder/'weights.pt'),
            source_sha256=base.shared.lift.digest(base.S/'results/train_lower/weights.pt'),
            encoder_sha256=base.shared.lift.digest(base.ENCODER),lower_encoder_sha256=base.shared.lift.digest(base.LOWER_ENCODER))
        base.write(folder/'training.json',meta);decisions[mode]=meta
    choice=min(decisions,key=lambda m:rank(decisions[m]['selected_metrics']))
    if decisions[choice]['selected_step']==0:choice='source'
    base.write(out/'decision.json',dict(selected=choice,selection_role='validation',runs=decisions,elapsed_seconds=perf_counter()-started))

def load_model(mode):
    if mode=='source':return base.saved_model(True)
    folder=S/'results'/mode;meta=base.read(folder/'training.json')
    for key,path in (('weights_sha256',folder/'weights.pt'),('encoder_sha256',base.ENCODER),('lower_encoder_sha256',base.LOWER_ENCODER)):
        if base.shared.lift.digest(path)!=meta[key]:raise ValueError(f'Checkpoint dependency changed: {path}')
    state=torch.load(folder/'weights.pt',weights_only=True,map_location='cpu')
    model=base.FullBodyNet(state['input_features']).eval();model.load_state_dict(state['state'])
    return model,state['normal']

@torch.no_grad()
def assess(args):
    decision=base.read(S/'results/decision.json')
    body,chair,locator=base.runtime();mesh=MeshTraining(body,chair)
    data=base.load('test',body,locator,True)
    base.write(S/'results/assessment_sha256.json',base.shared.shared.signature(S.parents[2],data.files))
    results={}
    for mode in ('source','surface','geometry'):
        model,normal=load_model(mode)
        result=evaluate(body,chair,mesh,data,model,normal,export=S/'results'/mode/'test')
        results[mode]=result;print(mode,result['aggregate'],flush=True)
    selected=decision['selected'];model,normal=load_model(selected)
    results['wrong_images']=evaluate(body,chair,mesh,data,model,normal,wrong=True)
    base.write(S/'results/evaluation.json',dict(selection=selected,results=results))
    q,t,_=base.decode(model,data.tokens[:,1],normal)
    # Prespecified example: first held-out combined motion; no cherry-picking.
    index=next(i for i,r in enumerate(data.rows) if r['action']=='combined')
    base.shared.lift.export(S/'demo/prediction',body,q[index],t[index])
    base.shared.lift.export(S/'demo/reference',body,data.q[index],data.t[index])
    base.write(S/'demo/checks.json',dict(id=data.rows[index]['id'],selected=selected,
        geometry=base.shared.full_mesh_checks(body,chair,q[index:index+1],t[index:index+1])))

@torch.no_grad()
def predict(args):
    destination=args.destination.resolve()
    if destination.exists() or not destination.is_relative_to(S.parents[2]):raise ValueError('Use a new project-local output directory')
    mode=base.read(S/'results/decision.json')['selected']
    records=sorted(base.read(args.case/'cameras.json'),key=lambda r:r['id'])
    if len(records)!=3 or len({r['id'] for r in records})!=3:raise ValueError('Expected exactly three calibrated pictures')
    body,chair,locator=base.runtime();pictures=base.shared.frames(args.case,records)
    cameras=torch.stack([base.shared.lift.camera_vector(r) for r in records])
    spatial=[];hook=locator.location.register_forward_pre_hook(lambda _,x:spatial.append(x[0][:,:24]))
    try:maps,confidence=locator(base.shared.lift.normalize(pictures))
    finally:hook.remove()
    visual=F.adaptive_avg_pool2d(spatial.pop(),(6,8)).flatten(1)
    upper=torch.cat((visual,base.shared.decode_pixels(maps).flatten(1)*2-1,confidence.sigmoid(),cameras),1)
    _,lower,_,crop_camera=base.shared.lift.observations(args.case,records)
    tokens=torch.cat((upper,base.encode_lower(lower,crop_camera)),1)[None]
    model,normal=load_model(mode);q,t,_=base.decode(model,tokens,normal)
    base.shared.lift.export(destination,body,q[0],t[0])
    base.write(destination/'checks.json',dict(selected=mode,geometry=base.shared.full_mesh_checks(body,chair,q,t)))

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('train','assess','predict'))
    parser.add_argument('--steps',type=int,default=600)
    parser.add_argument('--case',type=Path);parser.add_argument('--destination',type=Path)
    args=parser.parse_args()
    if args.steps<1:parser.error('steps must be positive')
    if args.phase=='predict' and (args.case is None or args.destination is None):parser.error('prediction needs --case and --destination')
    torch.set_num_threads(4);torch.set_num_interop_threads(1)
    dict(train=train,assess=assess,predict=predict)[args.phase](args)

if __name__=='__main__':main()
