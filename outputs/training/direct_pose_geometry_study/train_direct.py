"""Pilot screen and matched training of three direct pose variants."""
from hashlib import sha256
from time import perf_counter

import numpy as np
import torch
import torch.nn.functional as F

from azimuth.training.pose_net import fk_joints, pack_pose
from direct_data import ARCHIVE, PILOT_IDS, PILOT_PAIR, PILOT_TEST, TRIPLES, capture, labels
from direct_model import BASE, HERE, RESULTS, DirectPose, decode, digest, feet, model_inputs, pose_measurement, project_joints, read, write

GROUPS = ('A','B','C')
SEEDS = (343701,343702,343703)
STEPS = 400
VISIBLE_BODY = (0,3,6,9,12,15,16,17,18,19,20,21)
ENDPOINTS = (16,17,18,19,20,21)


def fk(body,q,t):
    return fk_joints(q,t,body.rest_joints,body.joint_offsets,body.parents,body.model_to_chair)


def loss(runtime, data, model, normals, ix, triple, physical):
    tokens = data.tokens[ix[:,None],triple]
    q,t,raw = decode(model,tokens,normals)
    predicted = fk(runtime.body,q,t)
    reference = data.joints[ix]
    truth = (pack_pose(data.q[ix],data.t[ix])-normals['mean'])/normals['scale']
    params = F.smooth_l1_loss(raw,truth,beta=.3)
    whole = F.smooth_l1_loss(predicted[:,:22]/.10,reference[:,:22]/.10,beta=.2)
    arms = F.smooth_l1_loss(predicted[:,ENDPOINTS]/.10,reference[:,ENDPOINTS]/.10,beta=.2)
    cameras = tokens[...,1170:1186]
    actual,depth = project_joints(reference[:,VISIBLE_BODY],cameras)
    projected,_ = project_joints(predicted[:,VISIBLE_BODY],cameras)
    valid = (depth>.05) & ((actual>=0)&(actual<=1)).all(-1)
    confidence = torch.cat((torch.ones_like(tokens[...,1164:1170]), .25+.75*tokens[...,1164:1170]),dim=-1)
    projection = (F.smooth_l1_loss(projected/.06,actual/.06,beta=.3,reduction='none').mean(-1)
                  * valid * confidence).sum()/(valid*confidence).sum().clamp_min(1.)
    result = .3*params + whole + arms + .30*projection
    if physical:
        for n,mesh in enumerate(data.widgets):
            relevant = data.groups[ix]==n
            if relevant.any():
                generated = mesh.vertices(q[relevant],t[relevant])
                d = mesh.losses(generated,data.surfaces[ix[relevant]])
                result = result + relevant.float().mean()*(
                    .15*d['mesh'] + .75*d['chair_penetration'] + .75*d['floor_penetration']
                    + .3*d['seat_contact'] + .08*d['sole_contact'])
    return result


def assess_pose(joints,reference,neutral,truth,observed,row):
    leg = row['action'] in ('left','right')
    meta = dict(row,action='base') if leg else row
    result = pose_measurement(joints,reference,neutral,truth,observed,meta)
    if leg and max(truth)>=35.:
        side = int(np.argmax(truth))
        result['checks']['major_lift'] = bool(observed[side]-observed[1-side]>=12.)
        result['good'] = all(result['checks'].values())
    return result


def neutrals(data,root):
    result = {}
    all_rows = read(root/'references'/('blind.json' if root==HERE else 'train.json'))['examples']
    if root!=HERE:
        all_rows += read(root/'references/val.json')['examples']
    by_id = {r['id']:r for r in all_rows}
    for sample in data.items:
        row=sample['row']
        name=row['family']+'_base'
        if row['family'] not in result:
            result[row['family']]=labels(root,by_id[name])[2]
    return result


@torch.no_grad()
def evaluate(runtime, model, normal, data, neutral, indices=None, triple=None):
    ix = list(range(len(data.items))) if indices is None else indices
    source = data.tokens[ix]
    if triple is not None:
        source=source[:,triple]
    poses,trans,values = decode(model,source,normal)
    output=[]
    for position,(item,p,t,raw) in enumerate(zip(ix,poses,trans,values,strict=True)):
        row=data.items[item]['row']
        check,joints=runtime.measurement(p,t,data.assets[row['furniture']])
        observed = BASE.foot_heights(check).tolist()
        truth = [row['height_mm'][s] for s in ('left','right')]
        score=assess_pose(joints.numpy(),data.joints[item].numpy(),neutral[row['family']],truth,observed,row)
        gap=BASE.seat_gap(check)
        clear=BASE.clear(check)
        seat=gap is not None and -.1<=gap<=5.
        points,_=project_joints(joints[None],source[position,:,1170:1186][None])
        target,depth=project_joints(data.joints[item][None],source[position,:,1170:1186][None])
        visible = (depth[0,:,:22]>.05)&((target[0,:,:22]>=0)&(target[0,:,:22]<=1)).all(-1)
        error=((points[0,:,:22]-target[0,:,:22])*torch.tensor([512.,384.])).norm(dim=-1)
        output.append(dict(id=row['id'],look=data.items[item]['look'],action=row['action'],family=row['family'],
                           asset=row['furniture'],metrics=score,complete=score['good'] and clear and seat,
                           floor_hit=check['ground_penetration_mm'],furniture_hit=check['maximum_sampled_penetration_mm'],
                           intersecting_triangles=sum(check['intersecting_triangles_by_component'].values()),
                           enclosed=check['components_enclosed_by_human_mesh'],collision_free=clear,seat_supported=seat,
                           seat_gap_mm=gap,projection_px=float(error[visible].mean()),raw_69=raw.tolist(),
                           pose=p.tolist(),translation=t.tolist(),joints=joints[:22].tolist()))
    return output


def summarize(rows):
    reach=[x['metrics']['wrist_mm'][0 if x['metrics']['active_side']=='left' else 1]
           for x in rows if x['metrics']['active_side'] is not None]
    return dict(total=len(rows),action=sum(x['metrics']['good'] for x in rows),
                major_arm=sum(x['metrics']['checks']['arm_direction'] for x in rows if x['metrics']['active_side'] is not None),
                reach_total=len(reach),match_contact=sum(x['complete'] for x in rows),
                physical=sum(x['collision_free'] and x['seat_supported'] for x in rows),
                collision=sum(x['collision_free'] for x in rows),seat=sum(x['seat_supported'] for x in rows),
                wrist_mm=float(np.mean(reach)) if reach else 0.,
                joint_mm=float(np.mean([x['metrics']['mean_joint_mm'] for x in rows])),
                projection_px=float(np.mean([x['projection_px'] for x in rows])),
                floor_max_mm=max(x['floor_hit'] for x in rows),furniture_max_sample_mm=max(x['furniture_hit'] for x in rows),
                intersecting=sum(x['intersecting_triangles']>0 for x in rows))


def updater(runtime,data,model,normals,rng,optimizer,indices,triples,physical):
    ix=indices[torch.randint(len(indices),(8,),generator=rng)]
    triple=triples[torch.randint(len(triples),(len(ix),),generator=rng)]
    batch=loss(runtime,data,model,normals,ix,triple,physical)
    optimizer.zero_grad(set_to_none=True)
    batch.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(),4.,error_if_nonfinite=True)
    optimizer.step()
    return ix,triple,float(batch.detach())


def pilot(runtime, source, normals, data, neutral):
    diagnostic=[i for i,x in enumerate(data.items) if x['row']['id'] in PILOT_IDS and x['look']=='wall_2']
    assert len(diagnostic)==6
    examples=torch.tensor([i for i,x in enumerate(data.items) if x['row']['id'] in PILOT_IDS])
    triples=torch.tensor(PILOT_PAIR)
    initial=summarize(evaluate(runtime,DirectPose(source,True).eval(),normals,data,neutral,diagnostic,PILOT_TEST))
    torch.manual_seed(SEEDS[0])
    rng=torch.Generator().manual_seed(SEEDS[0]+500)
    model=DirectPose(source,True)
    optimizer=torch.optim.AdamW(model.parameters(),lr=.00045,weight_decay=.003)
    tests=[]
    for step in range(1,601):
        updater(runtime,data,model,normals,rng,optimizer,examples,triples,False)
        if step%100==0:
            rows=evaluate(runtime,model.eval(),normals,data,neutral,diagnostic,PILOT_TEST)
            summary=summarize(rows)
            tests.append(dict(step=step,summary=summary))
            model.train()
            print('pilot',step,summary,flush=True)
            if summary['action']>=5 and summary['wrist_mm']<initial['wrist_mm']:
                write(RESULTS/'pilot.json',dict(initial=initial,history=tests,passed=True,held_triplet=PILOT_TEST,
                                               selected_ids=PILOT_IDS,cases=rows))
                return
    write(RESULTS/'pilot.json',dict(initial=initial,history=tests,passed=False,held_triplet=PILOT_TEST,
                                   selected_ids=PILOT_IDS,cases=rows))
    raise RuntimeError('Pilot did not meet rough pose and wrist gates')


def rank(row):
    metrics=row['metrics']
    return (-metrics['match_contact'],-metrics['action'],-metrics['physical'],
            metrics['wrist_mm']+.5*metrics['joint_mm'])


def trial(runtime,source,normals,data,val,neutral,group,seed):
    torch.manual_seed(seed)
    rng=torch.Generator().manual_seed(seed+500)
    net=DirectPose(source,group!='A')
    optimizer=torch.optim.AdamW(net.parameters(),lr=.0002,weight_decay=.003)
    folder=RESULTS/group/f'seed_{seed}'
    folder.mkdir(parents=True,exist_ok=True)
    indices=torch.arange(len(data.items))
    triplet=torch.tensor(TRIPLES)
    history,best=[],None
    receipt=sha256()
    for step in range(1,STEPS+1):
        index,three,batch=updater(runtime,data,net,normals,rng,optimizer,indices,triplet,group=='C')
        receipt.update(index.numpy().tobytes()+three.numpy().tobytes())
        if step%100==0:
            metrics=summarize(evaluate(runtime,net.eval(),normals,val,neutral))
            item=dict(step=step,metrics=metrics,loss=batch)
            if best is None or rank(item)<rank(best):
                best=item
                torch.save(net.state_dict(),folder/'weights.pt')
            history.append(item)
            net.train()
            print(group,seed,item,flush=True)
    path=folder/'weights.pt'
    record=dict(**best,history=history,seed=seed,sample_sha256=receipt.hexdigest(),
                path=path.relative_to(HERE).as_posix(),sha256=digest(path))
    write(folder/'training.json',record)
    return record


def run():
    clock=perf_counter()
    runtime,source,normals=model_inputs()
    data,val=capture(runtime,'train'),capture(runtime,'val')
    print('loaded',len(data.items),'train input sets and',len(val.items),'validation input sets',flush=True)
    example,ref=runtime.body(data.q[0],data.t[0],mesh=False)
    torch.testing.assert_close(fk(runtime.body,data.q[:1],data.t[:1])[0],ref,atol=4e-6,rtol=0.)
    neutral=neutrals(data,ARCHIVE)
    pilot(runtime,source,normals,data,neutral)
    independent=neutrals(val,ARCHIVE)
    baseline=summarize(evaluate(runtime,DirectPose(source,False).eval(),normals,val,independent))
    results={}
    for group in GROUPS:
        trials=[trial(runtime,source,normals,data,val,independent,group,seed) for seed in SEEDS]
        results[group]=dict(trials=trials,representative=sorted(trials,key=rank)[1])
    orders=[[row['sample_sha256'] for row in results[group]['trials']] for group in GROUPS]
    assert orders[0]==orders[1]==orders[2]
    sealed={name:digest(HERE/name) for name in ('plan.md','direct_model.py','direct_data.py','train_direct.py',
          'assess_direct.py','build_blind.py','render_blind.py','results/pilot.json')}
    write(RESULTS/'selection.json',dict(results=results,baseline=baseline,sealed=sealed,
          train_pose_count=len({x['row']['id'] for x in data.items}), validation_pose_count=len({x['row']['id'] for x in val.items}),
          train_appearance_count=len(data.items), validation_appearance_count=len(val.items),
          receipt=dict(**data.receipt,**val.receipt),elapsed_seconds=perf_counter()-clock))
    print('nine checkpoints sealed',flush=True)


if __name__=='__main__':
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    run()
