"""Assess foot evidence and exact support separately on untouched furniture."""
from collections import Counter
from itertools import combinations

import numpy as np
import torch

from foot_model import HERE, PRIOR, PROJECT, RESULTS, base, geometry, inputs, load_head, previous, read, write
from foot_model import local_cameras
from stable_fit import fit
from train_feet import HASH, capture, data_audit, infer_network, metrics


def footprint_comparison(data,selected):
    named = {'old_pose':(data.original,None)}
    for mode in ('low','high'):
        head = load_head(mode)
        logits,height = infer_network(head,data,mode)
        named[mode] = height,logits.argmax(-1)
        if mode==selected:
            blank,height_blank = infer_network(head,data,mode,blank=True)
            named['blank_selected'] = height_blank,blank.argmax(-1)
    comparison = {}
    for label,(height,state) in named.items():
        result = {'all':metrics(height,data.target,state)}
        for kind in ('bench','bed'):
            ids = torch.tensor([s['asset']['kind']==kind for s in data.items])
            result[kind] = metrics(height[ids],data.target[ids],None if state is None else state[ids])
        comparison[label] = result
    return comparison,named[selected][0]


@torch.no_grad()
def estimate_post(runtime,q,t,sample,reference,matrix,checks):
    _,joints = runtime.body(q,t,mesh=False)
    delta = (joints[:22]-reference[:22]).norm(dim=-1).mean().item()*1000.
    predicted,_ = base.shared.project_joints(joints[None,:22],matrix[None])
    expected,depth = base.shared.project_joints(reference[None,:22],matrix[None])
    valid = ((expected>=0)&(expected<=1)).all(-1)&(depth>0)
    px = ((predicted-expected)*torch.tensor([256.,192.])).norm(dim=-1)[valid].mean().item()
    height = previous.foot_heights(checks['final'])
    return dict(body_mm=delta,projection_px_at_256=px,feet=height.tolist(),
        collision_free=checks['collision_free'],seat_supported=checks['seat_supported'],
        supported=checks['collision_free'] and checks['seat_supported'],method=checks['method'],
        agreement_with_request=checks.get('target_contact_reached'))


def physical(runtime,data,predicted):
    output = []
    for index,sample in enumerate(data.items):
        q,t = sample['q'],sample['t']
        asset,tokens,contact = sample['asset'],sample['tokens'],sample['contact']
        ref = HERE/'references/cases'/sample['record']['id']/'reference/mesh.npz'
        with np.load(ref,allow_pickle=False) as mesh:
            joints = torch.tensor(mesh['joints_m'])
        folder = sample['folder']
        records = local_cameras(read(folder/'cameras.json'),read(folder/'registration.json')['world_from_furniture'])
        matrix = torch.stack([base.shared.lift.camera_vector(camera) for camera in records])
        row = dict(id=sample['record']['id'],style=sample['appearance'],kind=asset['kind'],
                   action=sample['record']['action'],ground_truth_mm=sample['target'].tolist())
        before = runtime.refine(q,t,tokens,asset,contact)
        fixed = fit(runtime,q,t,tokens,asset,contact)
        targeted = fit(runtime,q,t,tokens,asset,contact,height=predicted[index])
        for mode,result in (('legacy',before),('stable',fixed),('foot_guided',targeted)):
            pose,trans,checks = result
            row[mode] = estimate_post(runtime,pose,trans,sample,joints,matrix,checks)
        output.append(row)
        if (index+1)%10==0:
            print('complete geometric comparison',index+1,'/',len(data.items),flush=True)
    aggregate = {}
    for mode in ('legacy','stable','foot_guided'):
        aggregate[mode] = {}
        for kind in ('all','bench','bed'):
            items = [x for x in output if kind=='all' or x['kind']==kind]
            values = [x[mode] for x in items]
            old = torch.tensor([x['legacy']['feet'] for x in items])>8.
            truth = torch.tensor([x['ground_truth_mm'] for x in items])
            change = torch.tensor([x['feet'] for x in values])
            flips = (old==(truth>8.)) & ((change>8.)!=(truth>8.))
            r = metrics(change,truth)
            r.update(cases=len(items),collision_free=sum(x['collision_free'] for x in values),
                supported=sum(x['supported'] for x in values),
                matched_target=sum(x['agreement_with_request']==True for x in values),
                body_mm=float(np.mean([x['body_mm'] for x in values])),
                projection_px_at_256=float(np.mean([x['projection_px_at_256'] for x in values])),
                damaged_previously_correct_feet=int(flips.sum()),
                methods=dict(Counter(x['method'] for x in values)))
            aggregate[mode][kind] = r
    return dict(summary=aggregate,cases=output)


def main():
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    selection = read(RESULTS/'head_selection.json')
    chosen = selection['selected']
    identity = HASH(RESULTS/'head_selection.json')
    runtime = previous.Runtime()
    model,normal = previous.load_model('conditioned')
    sealed = read(RESULTS/'development_sha256.json')
    for name,stamp in sealed.items():
        assert HASH(PROJECT/name)==stamp,name
    groups = {}
    files = []
    collected = {}
    for split in ('test','fresh'):
        paths, rows, assets = data_audit(split)
        files.extend(paths)
        data = capture(split,runtime,model,normal,rows,assets)
        summary,prediction = footprint_comparison(data,chosen)
        collected[split] = data,prediction
        groups[split] = summary
        print(split,{name:r['all'] for name,r in summary.items()},flush=True)
    model_assets = []
    rigs = []
    for split in ('train','val','test','fresh'):
        rig = read(HERE/'captures'/f'{split}.json')['rigs']
        model_assets.append(set(rig))
        rigs.append({str((x['K'],x['R'],x['t'])) for group in rig.values() for x in group})
    assert all(not (model_assets[i]&model_assets[j] or rigs[i]&rigs[j]) for i,j in combinations(range(4),2))
    write(RESULTS/'acceptance_sha256.json',base.shared.shared.signature(PROJECT,files))
    write(RESULTS/'foot_evidence.json',dict(selected=chosen,selection_sha256=identity,groups=groups))
    physical_results = physical(runtime,*collected['fresh'])
    write(RESULTS/'physical_evaluation.json',physical_results)
    start = physical_results['summary']['legacy']['all']
    result = physical_results['summary']['foot_guided']['all']
    gates = dict(collision=result['collision_free']==result['cases'],supported=result['supported']>=start['supported'],
        foot_accuracy=result['lift_accuracy']>start['lift_accuracy'],height=result['height_mae_mm']<start['height_mae_mm'],
        pose=result['body_mm']<=start['body_mm']+1.)
    assert HASH(RESULTS/'head_selection.json')==identity
    write(RESULTS/'decision.json',dict(selected_head=chosen,recommended='foot_guided' if all(gates.values()) else 'legacy',gates=gates))
    print('end-to-end decision',gates,flush=True)


if __name__=='__main__':
    main()
