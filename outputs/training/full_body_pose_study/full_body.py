"""Train all 22 SMPL-X body rotations and translation from calibrated RGB."""
import argparse
from itertools import combinations
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
from PIL import Image
import torch
from torch import nn
import torch.nn.functional as F

S=Path(__file__).resolve().parent
sys.path.insert(0,str(S.with_name('direct_arm_pose_study')))
import direct_arm_study as shared
from azimuth.training.pose_net import pack_pose,unpack_pose
from azimuth.body import axis_angle_to_matrix

STYLES=('plain','varied')
ENCODER=S.with_name('arm_observation_refinement_study')/'upper/weights.pt'
LOWER_ENCODER=S.with_name('lower_body_material_contact_study')/'results/materials/weights.pt'
SEED=20261127

class FullBodyNet(nn.Module):
    def __init__(self,input_features=1186):
        super().__init__()
        self.view=nn.Sequential(nn.Linear(input_features,192),nn.LayerNorm(192),nn.SiLU(),nn.Linear(192,128),nn.SiLU())
        self.head=nn.Sequential(nn.Linear(256,192),nn.SiLU(),nn.Linear(192,69))
        nn.init.zeros_(self.head[-1].weight);nn.init.zeros_(self.head[-1].bias)
    def forward(self,tokens):
        views=self.view(tokens)
        return self.head(torch.cat((views.mean(1),views.amax(1)),1))

def read(path):return shared.app.read(path)
def write(path,data):shared.lift.write_json(path,data)

def rows(split):
    manifest='examples_train.json' if split=='train' else 'examples_dev.json' if split=='val' else 'examples.json'
    items=[r for r in read(S/'references'/manifest)['examples'] if r['split']==split]
    assert len(items)=={'train':96,'val':24,'test':48}[split]
    assert len({r['family'] for r in items})=={'train':16,'val':4,'test':8}[split]
    return sorted(items,key=lambda r:r['id'])

@torch.no_grad()
def load(split,body,locator,lower_evidence=False):
    examples=rows(split);images=[];cameras=[];poses=[];trans=[];files=[]
    crops=[];crop_cameras=[]
    for item in examples:
        pair=[]
        crop_pair=[];camera_pair=[]
        for style in STYLES:
            folder=S/'captures'/style/'cases'/item['id']/'views'
            records=sorted(read(folder/'cameras.json'),key=lambda r:r['id'])
            cam=torch.stack([shared.lift.camera_vector(r) for r in records])
            assert len(records)==(6 if split=='train' else 3)
            if style=='plain':cameras.append(cam)
            else:assert torch.equal(cam,cameras[-1])
            pair.append(shared.frames(folder,records));files.extend((folder/'cameras.json',*(folder/r['image'] for r in records)))
            if lower_evidence:
                _,lower,_,crop_cam=shared.lift.observations(folder,records)
                crop_pair.append(lower);camera_pair.append(crop_cam)
        images.append(torch.stack(pair))
        if lower_evidence:
            crops.append(torch.stack(crop_pair));crop_cameras.append(torch.stack(camera_pair))
        ref=S/'references/cases'/item['id']/'reference'
        q,t=shared.load_pose(ref/'pose.npz');poses.append(q);trans.append(t)
        files.extend((ref/'pose.npz',ref/'mesh.npz'))
    pictures=torch.stack(images);camera=torch.stack(cameras)
    spatial=[];handle=locator.location.register_forward_pre_hook(lambda _,x:spatial.append(x[0][:,:24]))
    tokens=[]
    try:
        for batch in pictures.flatten(0,2).split(24):
            heatmaps,confidence=locator(shared.lift.normalize(batch))
            visual=F.adaptive_avg_pool2d(spatial.pop(),(6,8)).flatten(1)
            pixels=shared.decode_pixels(heatmaps)
            tokens.append(torch.cat((visual,pixels.flatten(1)*2-1,confidence.sigmoid()),1))
    finally:handle.remove()
    visual=torch.cat(tokens).unflatten(0,pictures.shape[:3])
    cam=camera[:,None].expand(*visual.shape[:3],16)
    tokens=torch.cat((visual,cam),-1)
    if lower_evidence:
        crops=torch.stack(crops);crop_cameras=torch.stack(crop_cameras)
        extra=encode_lower(crops.flatten(0,2),crop_cameras.flatten(0,2))
        tokens=torch.cat((tokens,extra.unflatten(0,crops.shape[:3])),-1)
    q,t=torch.tensor(np.asarray(poses)),torch.tensor(np.asarray(trans))
    return SimpleNamespace(rows=examples,tokens=tokens,cameras=camera,q=q,t=t,
        joints=shared.reconstruct_joints(body,q,t),files=files)

@torch.no_grad()
def encode_lower(pictures,camera):
    locator=shared.lift.lower_locator().eval().requires_grad_(False)
    locator.load_state_dict(torch.load(LOWER_ENCODER,weights_only=True,map_location='cpu')['lower'])
    spatial=[];tokens=[]
    hook=locator.location.register_forward_pre_hook(lambda _,x:spatial.append(x[0][:,:24]))
    try:
        for batch in pictures.split(24):
            heatmaps,confidence=locator(shared.lift.normalize(batch))
            visual=F.adaptive_avg_pool2d(spatial.pop(),(6,8)).flatten(1)
            tokens.append(torch.cat((visual,shared.decode_pixels(heatmaps).flatten(1)*2-1,confidence.sigmoid()),1))
    finally:hook.remove()
    return torch.cat((torch.cat(tokens),camera),1)

def stats(data):
    values=pack_pose(data.q,data.t)
    return dict(mean=values.mean(0),scale=values.std(0).clamp_min(.04),fixed=data.q.mean(0))

def decode(model,tokens,normal):
    raw=model(tokens)
    q,t=unpack_pose(raw*normal['scale']+normal['mean'],normal['fixed'])
    return q,t,raw

def losses(body,data,ix,look,triple,model,normal):
    tokens=data.tokens[ix[:,None],look[:,None],triple]
    q,t,raw=decode(model,tokens,normal)
    joints=shared.reconstruct_joints(body,q,t)
    target=(pack_pose(data.q[ix],data.t[ix])-normal['mean'])/normal['scale']
    position=F.smooth_l1_loss(joints[:,:22]/.10,data.joints[ix,:22]/.10,beta=.2)
    selected=[4,5,7,8,10,11,18,19,20,21]
    endpoints=F.smooth_l1_loss(joints[:,selected]/.10,data.joints[ix][:,selected]/.10,beta=.2)
    rotations=F.smooth_l1_loss(axis_angle_to_matrix(q[:,:22]),axis_angle_to_matrix(data.q[ix,:22]),beta=.2)
    parameter=F.smooth_l1_loss(raw,target,beta=.3)
    cam=data.cameras[ix[:,None],triple]
    prediction,_=shared.project_joints(joints[:,:22],cam)
    reference,depth=shared.project_joints(data.joints[ix,:22],cam)
    visible=(depth>.01)&((reference>=0)&(reference<1)).all(-1)
    projection=F.smooth_l1_loss((prediction-reference)/.06,torch.zeros_like(reference),beta=.2,reduction='none').mean(-1)
    projection=(projection*visible).sum()/visible.sum().clamp_min(1)
    return position+endpoints+.25*parameter+.15*rotations+.15*projection

def metrics(joints,reference):
    error=(joints-reference).norm(dim=-1)*1000
    return dict(body22_mm=error[:,:22].mean().item(),upper_mm=error[:,[16,17,18,19,20,21]].mean().item(),
                lower_mm=error[:,[1,2,4,5,7,8,10,11]].mean().item(),torso_mm=error[:,[0,3,6,9,12,15]].mean().item())

def runtime():
    project=S.parents[2]
    body,chair,_,_,_=shared.lift.setup(project)
    locator=shared.lift.load_locator(ENCODER,'cpu').requires_grad_(False)
    return body,chair,locator

def saved_model(lower_evidence=False):
    folder=S/'results'/('train_lower' if lower_evidence else 'train')
    meta=read(folder/'training.json')
    if shared.lift.digest(folder/'weights.pt')!=meta['weights_sha256']:
        raise ValueError('Frozen full-body checkpoint changed')
    if shared.lift.digest(ENCODER)!=meta['encoder_sha256']:
        raise ValueError('Full-body checkpoint requires its original encoder')
    if lower_evidence and shared.lift.digest(LOWER_ENCODER)!=meta['lower_encoder_sha256']:
        raise ValueError('Full-body checkpoint requires its original lower encoder')
    state=torch.load(folder/'weights.pt',weights_only=True,map_location='cpu')
    model=FullBodyNet(state.get('input_features',1186)).eval();model.load_state_dict(state['state'])
    return model,state['normal']

def fit(args):
    body,chair,locator=runtime();train=load('train',body,locator,args.lower_evidence)
    pilot=args.phase=='pilot'
    if pilot:
        indices=list(range(24))
        train=SimpleNamespace(**{k:(v[indices] if torch.is_tensor(v) else [v[i] for i in indices] if k=='rows' else v) for k,v in vars(train).items()})
    val=train if pilot else load('val',body,locator,args.lower_evidence)
    out=S/'results'/(args.phase+('_lower' if args.lower_evidence else ''));out.mkdir(parents=True,exist_ok=False)
    write(out/'development_sha256.json',shared.shared.signature(S.parents[2],[*train.files,*val.files]))
    normal=stats(train);torch.manual_seed(SEED);model=FullBodyNet(train.tokens.shape[-1])
    optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.003)
    rng=torch.Generator().manual_seed(SEED+1)
    triples=torch.tensor(list(combinations(range(6),3)))
    best,score,history=None,float('inf'),[]
    for step in range(1,args.steps+1):
        ix=torch.randint(len(train.rows),(12,),generator=rng)
        look=torch.arange(12)%2;look=look[torch.randperm(12,generator=rng)]
        triple=triples[torch.randint(len(triples),(12,),generator=rng)]
        loss=losses(body,train,ix,look,triple,model,normal)
        optimizer.zero_grad(set_to_none=True);loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True);optimizer.step()
        if step%100==0 or step==args.steps:
            model.eval()
            with torch.no_grad():
                results={}
                for k,style in enumerate(STYLES):
                    q,t,_=decode(model,val.tokens[:,k,:3],normal)
                    results[style]=metrics(shared.reconstruct_joints(body,q,t),val.joints)
            objective=sum(r['body22_mm'] for r in results.values())/2
            row=dict(step=step,loss=loss.item(),validation=results,objective=objective)
            history.append(row);print(args.phase,row,flush=True)
            if objective<score:score=objective;best={k:v.clone() for k,v in model.state_dict().items()}
            model.train()
    file=out/'weights.pt';torch.save(dict(state=best,normal=normal,input_features=train.tokens.shape[-1]),file)
    write(out/'training.json',dict(steps=args.steps,seed=SEED,selected=min(history,key=lambda r:r['objective']),history=history,
        output_body_joints=22,output_parameters=69,weights_sha256=shared.lift.digest(file),encoder_sha256=shared.lift.digest(ENCODER),
        lower_evidence=args.lower_evidence,lower_encoder_sha256=shared.lift.digest(LOWER_ENCODER) if args.lower_evidence else None))

@torch.no_grad()
def assess(args):
    body,chair,locator=runtime();data=load('test',body,locator,args.lower_evidence)
    folder=S/'results'/('train_lower' if args.lower_evidence else 'train');meta=read(folder/'training.json')
    assert shared.lift.digest(folder/'weights.pt')==meta['weights_sha256']
    saved=torch.load(folder/'weights.pt',weights_only=True,map_location='cpu')
    model,normal=saved_model(args.lower_evidence)
    write(folder/'assessment_sha256.json',shared.shared.signature(S.parents[2],data.files))
    result={}
    for look,style in enumerate(STYLES):
        q,t,_=decode(model,data.tokens[:,look],normal)
        j=shared.reconstruct_joints(body,q,t)
        meanq,meant=unpack_pose(normal['mean'][None].expand(len(data.rows),-1),normal['fixed'])
        meanj=shared.reconstruct_joints(body,meanq,meant)
        shuffled=torch.arange(len(data.rows)).reshape(-1,6).roll(1,1).flatten()
        sq,st,_=decode(model,data.tokens[shuffled,look],normal)
        measures=dict(predicted=metrics(j,data.joints),mean=metrics(meanj,data.joints),
                      wrong_images=metrics(shared.reconstruct_joints(body,sq,st),data.joints))
        geometry=shared.full_mesh_checks(body,chair,q,t)
        per_action={}
        for action in ('base','left','right','reach','lean','combined'):
            mask=torch.tensor([r['action']==action for r in data.rows])
            per_action[action]=metrics(j[mask],data.joints[mask])
        rotation_error=(axis_angle_to_matrix(q[:,:22])-axis_angle_to_matrix(data.q[:,:22])).square().mean((0,2,3))
        result[style]=dict(metrics=measures,per_action=per_action,geometry=geometry,
            per_joint_rotation_matrix_mse=rotation_error.tolist(),predicted_pose_std=q[:,:22].std(0).tolist(),
            predicted_translation_std_m=t.std(0).tolist())
        print(style,measures,'geometry',geometry['chair_cases'],geometry['floor_cases'],flush=True)
        if style=='varied':
            index=next(i for i,r in enumerate(data.rows) if r['action']=='combined')
            demo=S/'demo'/('lower' if args.lower_evidence else 'upper')
            shared.lift.export(demo/'fullbody',body,q[index],t[index])
            shared.lift.export(demo/'reference',body,data.q[index],data.t[index])
        write(folder/'evaluation.json',result)

@torch.no_grad()
def predict(args):
    if args.case is None or args.destination is None:
        raise ValueError('Prediction requires --case and --destination')
    destination=args.destination.resolve()
    if destination.exists() or not destination.is_relative_to(S.parents[2]):
        raise ValueError('Use a new destination directory inside Azimuth')
    records=sorted(read(args.case/'cameras.json'),key=lambda r:r['id'])
    if len(records)!=3 or len({r['id'] for r in records})!=3:
        raise ValueError('Expected exactly three calibrated photographs')
    body,chair,locator=runtime()
    pictures=shared.frames(args.case,records)
    cam=torch.stack([shared.lift.camera_vector(r) for r in records])[None]
    spatial=[]
    hook=locator.location.register_forward_pre_hook(lambda _,x:spatial.append(x[0][:,:24]))
    try:heatmaps,confidence=locator(shared.lift.normalize(pictures))
    finally:hook.remove()
    pixels=shared.decode_pixels(heatmaps)
    visual=F.adaptive_avg_pool2d(spatial.pop(),(6,8)).flatten(1)
    tokens=torch.cat((visual,pixels.flatten(1)*2-1,confidence.sigmoid(),cam[0]),1)[None]
    if args.lower_evidence:
        _,lower,_,crop_cam=shared.lift.observations(args.case,records)
        tokens=torch.cat((tokens,encode_lower(lower,crop_cam)[None]),-1)
    model,normal=saved_model(args.lower_evidence)
    q,t,_=decode(model,tokens,normal)
    shared.lift.export(destination,body,q[0],t[0])
    check=shared.full_mesh_checks(body,chair,q,t)
    write(destination/'checks.json',dict(predicted_body_rotations=22,predicted_parameters=69,
            geometry=check,camera_ids=[r['id'] for r in records],
            requires_contact_refinement=bool(check['chair_cases'] or check['floor_cases'])))
    print(check,flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=('pilot','train','assess','predict'))
    p.add_argument('--steps',type=int,default=1200)
    p.add_argument('--case',type=Path)
    p.add_argument('--destination',type=Path)
    p.add_argument('--lower-evidence',action='store_true')
    args=p.parse_args();torch.set_num_threads(4);torch.set_num_interop_threads(1)
    if args.phase=='assess':assess(args)
    elif args.phase=='predict':predict(args)
    else:fit(args)

if __name__=='__main__':main()
