"""Compare the original and two controlled readouts on reserved wall palettes."""
from copy import deepcopy
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch

import assess_conditions as base
from fit_wall_reader import ROOT, SOURCE, LOOKS, feats, joints, manifest, metric, path_for
from assess_conditions import MODEL, baseline_fit, digest, feet, pose_measurement, read, readings, write
from train_views import load_checkpoint


def initialize():
    global runtime, body, normal, readouts, feet_head
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    runtime = feet.previous.Runtime()
    body,normal = feet.previous.load_model('conditioned')
    foot = read(MODEL/'results/selection.json')
    feet_head = load_checkpoint(foot['variants']['control']['representative'])
    selection = read(ROOT/'results/selection.json')
    original = deepcopy(runtime.original.locator.location)
    readouts = {'original':original}
    for name,profiles in selection['profiles'].items():
        record = profiles['picked']
        path = ROOT/record['path']
        assert digest(path)==record['sha256']
        decoder = deepcopy(original)
        decoder.load_state_dict(torch.load(path,weights_only=True))
        readouts[name] = decoder


def replay(job):
    row,asset,look = job
    path = path_for(row,look)
    cameras = feet.local_cameras(read(path/'cameras.json'),read(path/'registration.json')['world_from_furniture'])
    reference,neutral = joints(row['id']),joints(row['family']+'_base')
    truth = [row['height_mm'][side] for side in ('left','right')]
    result=dict(id=row['id'],family=row['family'],look=look,kind=asset['kind'],action=row['action'])
    for label,decoder in readouts.items():
        runtime.original.locator.location = decoder
        item = feet.inputs(runtime,body,normal,path,cameras,asset)
        item['asset'] = asset
        logit,raw,_ = readings(feet_head,item)
        q,t,checks = baseline_fit(runtime,item,logit,raw)
        _,p = runtime.body(q,t,mesh=False)
        _,initial = runtime.body(item['q'],item['t'],mesh=False)
        final = pose_measurement(p.numpy(),reference,neutral,truth,feet.previous.foot_heights(checks['final']).tolist(),row)
        start = pose_measurement(initial.numpy(),reference,neutral,truth,item['original'].tolist(),row)
        result[label] = dict(initial=start,final=final,collision_free=checks['collision_free'],
                             supported=checks['seat_supported'],
                             complete=final['good'] and checks['collision_free'] and checks['seat_supported'])
    return result


def verify_splits():
    sets=[]
    for split in ('train','val','test'):
        d=manifest(split)
        families={row['family'] for row in d['rows']}
        assets={row['furniture'] for row in d['rows']}
        camera={str((x['K'],x['R'],x['t'])) for row in d['rows']
                for x in read(path_for(row,'base')/'cameras.json')}
        colors={tuple(color) for color in d['wall_palette']}
        sets.append((families,assets,camera,colors))
    assert all(not(a & b) for i in range(len(sets)) for j in range(i)
               for a,b in zip(sets[i],sets[j],strict=True))


def run():
    decision = read(ROOT/'results/selection.json')
    assert digest(ROOT/'plan.md')==decision['plan']
    assert all(digest(ROOT/f'{s}.json')==v for s,v in decision['manifests'].items())
    verify_splits()
    d=manifest('test')
    assets={name:feet.geometry(SOURCE/'furniture'/name) for name in {x['furniture'] for x in d['rows']}}
    queue=[(row,assets[row['furniture']],look) for row in d['rows'] for look in LOOKS]
    output=[]
    with ProcessPoolExecutor(max_workers=6,initializer=initialize) as pool:
        for record in pool.map(replay,queue,chunksize=1):
            output.append(record)
            if len(output)%9==0:
                print('wall test reconstructed',len(output),'/',len(queue),flush=True)
    initialize()
    X,truth=feats(runtime.original.locator,'test')
    results={}
    for name,decoder in readouts.items():
        results[name]={'pixels':metric(decoder,X,truth)}
        for condition in ('base','changed'):
            values=[row[name] for row in output if (row['look']=='base')==(condition=='base')]
            results[name][condition]=dict(total=len(values),correct=sum(x['complete'] for x in values),
                      initial=sum(x['initial']['good'] for x in values),physical=sum(x['collision_free'] and x['supported'] for x in values),
                      wrist_mm=float(np.mean([np.mean(x['final']['wrist_mm']) for x in values])),
                      joints_mm=float(np.mean([x['final']['mean_joint_mm'] for x in values])))
    old,plain,mixed=(results[n] for n in ('original','base_only','mixed_wall'))
    gates=dict(appearance=mixed['changed']['correct']>max(old['changed']['correct'],plain['changed']['correct']),
               no_baseline_loss=mixed['base']['correct']>=old['base']['correct'],
               target=mixed['changed']['correct']>=.9*mixed['changed']['total'],
               physical=all(mixed[k]['physical']==mixed[k]['total'] for k in ('base','changed')))
    write(ROOT/'results/test.json',dict(results=results,cases=output,gates=gates,
          recommended='mixed_wall' if all(gates.values()) else 'original',
          selection_sha256=digest(ROOT/'results/selection.json')))
    print(results,gates,flush=True)


if __name__=='__main__':
    run()
