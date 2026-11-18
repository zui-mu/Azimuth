"""Compare whole-frame and calibrated upper-body crops for direct SMPL-X arms."""
import argparse
import copy
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
from PIL import Image
import torch

STUDY = Path(__file__).resolve().parent
PREVIOUS = STUDY.with_name('arm_observation_refinement_study')
sys.path.insert(0,str(PREVIOUS))
import run_study as earlier
arm=earlier.arm
OLD=earlier.OLD
SEED=20261125
INITIAL=PREVIOUS/'upper/weights.pt'

def origin(row):
    if row['id'].startswith('arm_train_'): return OLD
    if row['id'].startswith('newarm_'): return PREVIOUS
    return STUDY

def bounds(camera):
    # Fixed chair-space upper-body volume, independent of the reference pose.
    from itertools import product
    points=torch.tensor(list(product((-.84,.84),(-.30,.95),(.13,1.16))),dtype=torch.float32)
    uv,depth=arm.project_joints(points[None],arm.lift.camera_vector(camera)[None,None])
    w,h=camera['width'],camera['height']
    if (depth<=.02).any(): return (0,0,w,h)
    image=uv[0,0]*torch.tensor([w,h])
    lo=(image.amin(0)-3).floor().int();hi=(image.amax(0)+3).ceil().int()
    return (max(0,int(lo[0])),max(0,int(lo[1])),min(w,int(hi[0])),min(h,int(hi[1])))

def crop_record(record,box):
    left,top,right,bottom=box
    if right-left<12 or bottom-top<12: raise ValueError('Empty upper-body crop')
    k=np.array(record['K'],dtype=float)
    k[0,2]-=left;k[1,2]-=top
    return dict(record,K=k.tolist(),width=right-left,height=bottom-top)

def prepare(args):
    ref=STUDY/'references';ref.mkdir(parents=True,exist_ok=True)
    prior=arm.app.read(PREVIOUS/'references/examples_dev.json')['examples']
    rows=list(prior)
    model=earlier.builder.make_builder(args.project)
    for n in range(8):
        family=f'local_test_{n+1:02d}'
        if all((ref/'cases'/f'{family}_{a}'/'reference/quality.json').exists() for a in earlier.builder.ACTIONS):
            rows.extend(earlier.support.saved_row(ref,family,a) for a in earlier.builder.ACTIONS)
            continue
        rng=np.random.default_rng(np.random.SeedSequence([934512,n,117]))
        motions=earlier.support.balanced_family(model,rng,'test',n)
        for action,(fitted,quality) in motions.items():
            rows.append(earlier.builder.write_case(ref,'test',family,action,fitted,quality,model.model.faces))
        print('ready',family,flush=True)
    payload={'examples':rows,'test_seed':934512}
    arm.lift.write_json(ref/'examples.json',payload)
    arm.lift.write_json(ref/'examples_dev.json',{'examples':prior})

def rows_for(role):
    name='examples.json' if role=='test' else 'examples_dev.json'
    rows=[r for r in arm.app.read(STUDY/'references'/name)['examples'] if r['split']==role]
    expected={'train':28,'val':4,'test':8}[role]
    assert len(rows)==expected*5 and len({r['family'] for r in rows})==expected
    return sorted(rows,key=lambda r:r['id'])

def collect(args,role,branch):
    rows=rows_for(role)
    images=[];full=[];cameras=[];worldcams=[];poses=[];positions=[];joints=[];files=[];boxes=[]
    for row in rows:
        root=origin(row);looks=[];entire=[]
        for style in arm.STYLE:
            path=root/'captures'/style/'cases'/row['id']/'views'
            records=sorted(arm.app.read(path/'cameras.json'),key=lambda r:r['id'])
            assert len(records)==(6 if role=='train' else 3)
            frames=[];uncut=[];cams=[];world=[];cuts=[]
            for rec in records:
                with Image.open(path/rec['image']) as f: rgb=f.convert('RGB')
                assert rgb.size==(rec['width'],rec['height'])
                box=bounds(rec) if branch=='crop' else (0,0,rec['width'],rec['height'])
                frames.append(arm.lift.image_tensor(rgb.crop(box)))
                uncut.append(arm.lift.image_tensor(rgb))
                cams.append(arm.lift.camera_vector(crop_record(rec,box)))
                world.append(arm.lift.camera_vector(rec));cuts.append(box)
                files.append(path/rec['image'])
            files.append(path/'cameras.json')
            looks.append(torch.stack(frames));entire.append(torch.stack(uncut))
            if style=='plain':
                cameras.append(torch.stack(cams));worldcams.append(torch.stack(world));boxes.append(cuts)
        images.append(torch.stack(looks));full.append(torch.stack(entire))
        stem=root/'references/cases'/row['id']/'reference'
        q,t=arm.load_pose(stem/'pose.npz');poses.append(q);positions.append(t)
        with np.load(stem/'mesh.npz') as f:joints.append(f['joints_m'])
        files.extend((stem/'pose.npz',stem/'mesh.npz'))
    q,t=torch.tensor(np.asarray(poses)),torch.tensor(np.asarray(positions))
    lookup={(r['family'],r['action']):i for i,r in enumerate(rows)}
    return SimpleNamespace(rows=rows,images=torch.stack(images),cameras=torch.stack(cameras),
        original_images=torch.stack(full),original_cameras=torch.stack(worldcams),boxes=torch.tensor(boxes),
        q=q,t=t,full_joints=torch.tensor(np.asarray(joints)),joints=torch.tensor(np.asarray(joints))[:,arm.ARMS],
        base=torch.tensor([lookup[r['family'],'base'] for r in rows]),files=files)

def locator_train(args):
    sys.path.insert(0,str(STUDY.with_name('lower_body_scene_appearance_study')))
    import train_upper_appearance as upper
    tr,val=[collect(args,r,args.branch) for r in ('train','val')]
    _,chair,_,_=arm.common_runtime(args)
    def labels(data):
        px,depth=upper.project_joints(data.full_joints[:,upper.POINT_IDS],data.cameras)
        inside=(depth>.01)&((px>=0)&(px<1)).all(-1)
        visible=upper.joint_visibility(data.full_joints,data.cameras,chair)[...,upper.VIS_IDS]&inside
        return SimpleNamespace(full={style:data.images[:,i].flatten(0,1) for i,style in enumerate(arm.STYLE)},
                               pixels=px.flatten(0,1),framed=inside.flatten(0,1),visible=visible.flatten(0,1))
    train,validation=labels(tr),labels(val)
    out=STUDY/'upper'/args.branch;out.mkdir(parents=True,exist_ok=False)
    arm.lift.write_json(out/'development_sha256.json',arm.shared.signature(args.project,[*tr.files,*val.files,STUDY/'references/examples_dev.json']))
    model=arm.lift.load_locator(INITIAL,'cpu').requires_grad_(True)
    optimizer=torch.optim.AdamW(model.parameters(),lr=.0003)
    rng=torch.Generator().manual_seed(SEED)
    batch=torch.stack(list(train.full.values()));best=None;score=float('inf');history=[]
    for step in range(1,args.steps+1):
        ix=torch.randint(batch.shape[1],(12,),generator=rng);style=upper.paired_styles(12,rng)
        model.train();maps,vis=model(arm.lift.normalize(batch[style,ix]))
        loss=upper.objective(maps,vis,train.pixels[ix],train.visible[ix],train.framed[ix])
        optimizer.zero_grad(set_to_none=True);loss.backward();optimizer.step()
        if step%100==0 or step==args.steps:
            model.eval();objective,report=upper.validate(model,validation)
            row=dict(step=step,loss=loss.item(),objective_px=objective,validation=report)
            history.append(row);print(args.branch,row,flush=True)
            if objective<score:score=objective;best={k:v.clone() for k,v in model.state_dict().items()}
    weight=out/'weights.pt'
    torch.save(dict(model_state=best,image_size=list(arm.lift.IMAGE_SIZE),joint_names=list(upper.POINT_NAMES)),weight)
    arm.lift.write_json(out/'training.json',dict(weights_sha256=arm.lift.digest(weight),history=history,
        selected=min(history,key=lambda r:r['objective_px']),steps=args.steps,seed=SEED,initialization_sha256=arm.lift.digest(INITIAL)))

def hooks(args):
    original_features=arm.features
    old_locator=arm.lift.load_locator(INITIAL,'cpu').eval()
    def features(data,locator,body,base,stats):
        full=copy.copy(data);full.images=data.original_images;full.cameras=data.original_cameras
        original=original_features(full,old_locator,body,base,stats)
        encoded=original_features(data,locator,body,base,stats)
        encoded.q,encoded.t=original.q,original.t
        flatq=original.q.flatten(0,2);flatt=original.t.flatten(0,2)
        shoulders=arm.reconstruct_joints(body,flatq,flatt)[:,(16,17)].unflatten(0,original.q.shape[:3])
        obs=encoded.observed;valid=encoded.weight>0
        relative=(obs-shoulders[...,(0,1,0,1,0,1),:])/.35
        measured=torch.cat((torch.where(valid[...,None],relative.clamp(-3,3),0.),valid[...,None]),-1)
        encoded.context=torch.cat((measured.flatten(-2),original.q[...,arm.TORSO,:].flatten(-2),shoulders.flatten(-2)*2),-1)
        return encoded
    arm.features=features
    arm.capture=lambda a,rows,role:collect(args,{'train':'train','val':'val','holdout':'test'}[role],args.branch)
    original_select=arm.select_rows
    arm.select_rows=lambda ref,manifest,split,count: rows_for(split)
    arm.UPPER_ROOT=STUDY/'upper'/args.branch

def head_train(args):
    hooks(args)
    args.output=STUDY/'results'/args.branch
    pilot=args.output/'pilot';pilot.mkdir(parents=True,exist_ok=True)
    arm.lift.write_json(pilot/'training.json',arm.app.read(OLD/'results/pilot/training.json'))
    args.phase='train';arm.fit(args)

@torch.no_grad()
def assess(args):
    from arm_ik import solve_arm_ik
    from lift_mesh import LiftMeshRefiner
    hooks(args);args.output=STUDY/'results'/args.branch
    model=arm.model_from_disk(args,audit_development=True)
    data=collect(args,'test',args.branch)
    arm.lift.write_json(args.output/'assessment_sha256.json',arm.shared.signature(args.project,[*data.files,STUDY/'references/examples.json']))
    body,chair,base,stats=arm.common_runtime(args)
    encoded=arm.features(data,arm.upper(args),body,base,stats)
    p,c,_=arm.image_features(arm.upper(args),data.images)
    gold,depth=arm.project_joints(data.joints,data.cameras)
    visible=(depth>.01)&((gold>=0)&(gold<1)).all(-1)
    out={};predictions={}
    for look,style in enumerate(arm.STYLE):
        # Report each error in original-source pixel units, common to both branches.
        sizes=data.boxes[:,:,2:]-data.boxes[:,:,:2]
        err=((p[:,look]-gold)*sizes[:,:,None]).norm(dim=-1)
        valid=encoded.weight[:,look,0]>0
        xyz=(encoded.observed[:,look,0]-data.joints).norm(dim=-1)*1000
        out[style]={'wrist_2d_px':err[:,:,4:][visible[:,:,4:]].mean().item(),
            'wrist_3d_mm':xyz[:,4:][valid[:,4:]].mean().item()}
        q,t=encoded.q[:,look,0],encoded.t[:,look,0]
        direct,j=arm.eval_direct(model,encoded,body,look)
        ik=solve_arm_ik(body,q,t,encoded.observed[:,look,0,2:],encoded.weight[:,look,0,2:])
        for name,pose in (('previous',q),('ik',ik),('direct',direct)):
            joint=arm.reconstruct_joints(body,pose,t)[:,arm.ARMS]
            out[style][name]={'score':arm.measure(data,joint),'mesh':arm.full_mesh_checks(body,chair,pose,t)}
        solver=LiftMeshRefiner(args.project,body=body,chair=chair)
        corrected=torch.stack([torch.tensor(solver.refine(pose.numpy(),pos.numpy(),left_height_m=0,right_height_m=0)[0]) for pose,pos in zip(direct,t)])
        joint=arm.reconstruct_joints(body,corrected,t)[:,arm.ARMS]
        out[style]['contact']={'score':arm.measure(data,joint),'mesh':arm.full_mesh_checks(body,chair,corrected,t)}
        predictions[style]=direct[:,16:20].tolist()
        print(args.branch,style,{name:out[style][name]['score']['reach_recovered'] for name in ('previous','ik','direct','contact')},out[style]['wrist_2d_px'],flush=True)
        arm.lift.write_json(args.output/'evaluation.json',out)
    arm.lift.write_json(args.output/'predicted_angles.json',predictions)


@torch.no_grad()
def predict(args):
    from lift_mesh import LiftMeshRefiner
    if args.case is None or args.destination is None:
        raise ValueError('Prediction requires a case and an output directory')
    output=args.destination.resolve()
    if output.exists() or not output.is_relative_to(args.project):
        raise ValueError('Choose a new output directory inside Azimuth')
    records=sorted(arm.app.read(args.case/'cameras.json'),key=lambda r:r['id'])
    if len(records)!=3 or len({r['id'] for r in records})!=3:
        raise ValueError('Expected three distinct calibrated photographs')
    all_frames=[];crop_frames=[];full_cameras=[];crop_cameras=[]
    for rec in records:
        if np.any(np.asarray(rec.get('distortion',0))!=0):raise ValueError('Undistort inputs first')
        with Image.open(args.case/rec['image']) as f:rgb=f.convert('RGB')
        if rgb.size!=(rec['width'],rec['height']):raise ValueError('Calibration dimensions mismatch')
        box=bounds(rec) if args.branch=='crop' else (0,0,rec['width'],rec['height'])
        all_frames.append(arm.lift.image_tensor(rgb));crop_frames.append(arm.lift.image_tensor(rgb.crop(box)))
        full_cameras.append(arm.lift.camera_vector(rec));crop_cameras.append(arm.lift.camera_vector(crop_record(rec,box)))
    whole,local,world,calibrated=[torch.stack(x)[None] for x in (all_frames,crop_frames,full_cameras,crop_cameras)]
    body,chair,base,stats=arm.common_runtime(args)
    old=arm.lift.load_locator(INITIAL,'cpu').eval()
    pixels,confidence,visual=arm.image_features(old,whole)
    _,_,q0,t0,_,_=arm.spatial_inputs(pixels,confidence,visual,world,body,base,stats)
    arm.UPPER_ROOT=STUDY/'upper'/args.branch
    args.output=STUDY/'results'/args.branch
    model=arm.model_from_disk(args)
    pixel,conf,visual=arm.image_features(arm.upper(args),local)
    token,_,_,_,observed,weight=arm.spatial_inputs(pixel,conf,visual,calibrated,body,base,stats)
    shoulders=arm.reconstruct_joints(body,q0,t0)[:,(16,17)]
    relative=(observed-shoulders[:,(0,1,0,1,0,1)])/.35
    context=torch.cat((torch.cat((torch.where((weight>0)[...,None],relative.clamp(-3,3),0.),(weight>0)[...,None]),-1).flatten(1),
                       q0[:,arm.TORSO].flatten(1),shoulders.flatten(1)*2),1)
    q=arm.apply_rotations(q0,model(token,context))
    solver=LiftMeshRefiner(args.project,body=body,chair=chair)
    cq,ct,check=solver.refine(q[0].numpy(),t0[0].numpy(),left_height_m=0.,right_height_m=0.)
    arm.lift.export(output,body,cq,ct)
    arm.lift.write_json(output/'checks.json',dict(branch=args.branch,contact=check,source_camera_ids=[r['id'] for r in records]))
    print(check['collision_free'],check['measured_height_mm'],flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=('prepare','locator','head','assess','predict'))
    p.add_argument('--branch',choices=('whole','crop'),default='crop')
    p.add_argument('--steps',type=int,default=1000)
    p.add_argument('--case',type=Path)
    p.add_argument('--destination',type=Path)
    args=p.parse_args();args.project=STUDY.parents[2];args.study=STUDY
    torch.set_num_threads(4);torch.set_num_interop_threads(1)
    {'prepare':prepare,'locator':locator_train,'head':head_train,'assess':assess,'predict':predict}[args.phase](args)

if __name__=='__main__':main()
