"""Extend paired arm data and compare frozen versus motion-trained image observations."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

STUDY = Path(__file__).resolve().parent
OLD = STUDY.with_name('direct_arm_pose_study')
sys.path.insert(0, str(OLD))
import direct_arm_study as arm
import build_direct_arm_references as builder
import resume_direct_arm_references as support

from azimuth.case import write_json

COUNTS = {'train':8,'val':4,'test':8}
SEEDS = {'train':811234,'val':824567,'test':838901}

def prepare(args):
    root = STUDY/'references'
    root.mkdir(parents=True,exist_ok=True)
    previous = arm.app.read(OLD/'references/examples_train.json')
    rows = list(previous['examples'])
    model = builder.make_builder(args.project)
    for split,count in COUNTS.items():
        for n in range(count):
            family=f'newarm_{split}_{n+1:02d}'
            if all((root/'cases'/f'{family}_{action}'/'reference/quality.json').exists() for action in builder.ACTIONS):
                rows.extend(support.saved_row(root,family,action) for action in builder.ACTIONS)
                continue
            rng=np.random.default_rng(np.random.SeedSequence([SEEDS[split],n,29179]))
            poses=support.balanced_family(model,rng,split,n)
            for action,(fitted,report) in poses.items():
                rows.append(builder.write_case(root,split,family,action,fitted,report,model.model.faces))
            print('generated',family,flush=True)
        payload={'examples':rows, 'role':'paired arm observation refinement', 'seeds':SEEDS}
        if split=='train': write_json(root/'examples_train.json',payload)
        if split=='val': write_json(root/'examples_dev.json',payload)
    write_json(root/'examples.json',payload)

def sources():
    original_capture=arm.capture
    original_select=arm.select_rows
    def select(ref,manifest,split,count):
        return original_select(ref,manifest,split,28 if split=='train' and count==20 else count)
    arm.select_rows=select
    def capture(args,rows,role):
        old=[r for r in rows if r['id'].startswith('arm_train_')]
        new=[r for r in rows if not r['id'].startswith('arm_train_')]
        if not old: return original_capture(args,rows,role)
        from types import SimpleNamespace
        oldargs=SimpleNamespace(study=OLD)
        if not new: return original_capture(oldargs,rows,role)
        first,second=original_capture(oldargs,old,role),original_capture(args,new,role)
        if not torch.equal(first.cameras[0],second.cameras[0]): raise ValueError('Training rigs differ')
        combined={}
        for key,value in vars(first).items():
            if key=='base': continue
            combined[key]=torch.cat((value,getattr(second,key))) if torch.is_tensor(value) else value+getattr(second,key)
        lookup={(r['family'],r['action']):i for i,r in enumerate(combined['rows'])}
        combined['base']=torch.tensor([lookup[r['family'],'base'] for r in combined['rows']])
        return SimpleNamespace(**combined)
    arm.capture=capture

def train_locator(args):
    sys.path.insert(0,str(STUDY.with_name('lower_body_scene_appearance_study')))
    import train_upper_appearance as upper
    ref=STUDY/'references'
    chair=arm.app.read(args.project/arm.lift.CHAIR)
    allrows=arm.app.read(ref/'examples_dev.json')['examples']
    def collect(split):
        rows=[r for r in allrows if r['split']==split]
        images={s:[] for s in upper.APPEARANCES}
        px,vis,framed,paths=[],[],[],[]
        for row in rows:
            origin=OLD if row['id'].startswith('arm_train_') else STUDY
            with np.load(origin/'references/cases'/row['id']/'reference/mesh.npz') as mesh:
                joints=torch.tensor(mesh['joints_m'],dtype=torch.float32)[None]
            for style in upper.APPEARANCES:
                folder=origin/'captures'/style/'cases'/row['id']/'views'
                records=sorted(arm.app.read(folder/'cameras.json'),key=lambda r:r['id'])
                images[style].extend(arm.frames(folder,records))
                paths.extend((folder/'cameras.json',*(folder/r['image'] for r in records)))
            cam=torch.stack([arm.lift.camera_vector(r) for r in records])[None]
            target,depth=upper.project_joints(joints[:,upper.POINT_IDS],cam)
            inside=(depth>.01)&((target>=0)&(target<1)).all(-1)
            visible=upper.joint_visibility(joints,cam,chair)[...,upper.VIS_IDS]&inside
            px.append(target[0]);vis.append(visible[0]);framed.append(inside[0])
            paths.append(origin/'references/cases'/row['id']/'reference/mesh.npz')
        from types import SimpleNamespace
        return SimpleNamespace(full={s:torch.stack(v) for s,v in images.items()},pixels=torch.cat(px),visible=torch.cat(vis),framed=torch.cat(framed),paths=paths)
    tr,val=collect('train'),collect('val')
    source=arm.UPPER_ROOT/'weights.pt'
    model=arm.lift.load_locator(source,'cpu').requires_grad_(True)
    out=args.locator_output
    out.mkdir(parents=True,exist_ok=False)
    arm.lift.write_json(out/'development_sha256.json',arm.shared.signature(args.project,[*tr.paths,*val.paths,ref/'examples_dev.json']))
    optimizer=torch.optim.AdamW(model.parameters(),lr=.00035)
    rng=torch.Generator().manual_seed(20261124)
    pictures=torch.stack([tr.full[s] for s in upper.APPEARANCES])
    best,bestscore,log=None,float('inf'),[]
    for step in range(1,args.steps+1):
        ix=torch.randint(pictures.shape[1],(12,),generator=rng)
        style=upper.paired_styles(12,rng)
        model.train();maps,conf=model(arm.lift.normalize(pictures[style,ix]))
        loss=upper.objective(maps,conf,tr.pixels[ix],tr.visible[ix],tr.framed[ix])
        optimizer.zero_grad(set_to_none=True);loss.backward();optimizer.step()
        if step%100==0 or step==args.steps:
            model.eval();score,metrics=upper.validate(model,val)
            log.append(dict(step=step,loss=loss.item(),objective_px=score,validation=metrics));print(log[-1],flush=True)
            if score<bestscore: bestscore=score;best={k:v.clone() for k,v in model.state_dict().items()}
    file=out/'weights.pt'
    torch.save(dict(model_state=best,image_size=list(arm.lift.IMAGE_SIZE),joint_names=list(upper.POINT_NAMES)),file)
    arm.lift.write_json(out/'training.json',dict(weights_sha256=arm.lift.digest(file),steps=args.steps,history=log,selected=min(log,key=lambda x:x['objective_px']),initialization_sha256=arm.lift.digest(source)))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=('prepare','locator','train','assess'))
    p.add_argument('--branch',choices=('frozen','refined'),default='refined')
    p.add_argument('--steps',type=int,default=1000)
    p.add_argument('--threads',type=int,default=4)
    p.add_argument('--output',type=Path,default=STUDY/'results')
    p.add_argument('--locator-output',type=Path,default=STUDY/'upper')
    args=p.parse_args();args.project=STUDY.parents[2];args.study=STUDY
    args.output=args.output.resolve()
    args.locator_output=args.locator_output.resolve()
    if not all(path.is_relative_to(args.project) for path in (args.output,args.locator_output)):
        raise ValueError('Store experiment outputs inside Azimuth')
    torch.set_num_threads(args.threads);torch.set_num_interop_threads(1)
    if args.phase=='prepare': prepare(args);return
    if args.phase=='locator': train_locator(args);return
    sources()
    if args.branch=='refined': arm.UPPER_ROOT=args.locator_output
    args.output=args.output/args.branch
    if args.phase=='train':
        args.output.mkdir(parents=True,exist_ok=True)
        pilot=args.output/'pilot';pilot.mkdir(exist_ok=True)
        arm.lift.write_json(pilot/'training.json',arm.app.read(OLD/'results/pilot/training.json'))
        args.phase='train';arm.fit(args)
    else:
        select = arm.select_rows
        def assessment_rows(reference, manifest, split, count):
            rows = select(reference, manifest, split, count)
            # The evaluator inspects one training rig. Its local sample must be newly rendered.
            if split == 'train':
                rows = sorted(rows, key=lambda row: row['id'].startswith('arm_train_'))
            return rows
        arm.select_rows = assessment_rows
        arm.assess(args)

if __name__=='__main__': main()
