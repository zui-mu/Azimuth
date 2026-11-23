"""Replay the validation-selected checkpoint with the standalone triplet input path."""
import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch

from study_data import HERE, STYLES, TRIPLES, digest, feet, preceding, read, write
from evaluate_feet import estimate_post
from evaluate_views import readings, summarize
from solve import baseline_fit
from train_views import RESULTS, load_checkpoint


def initialize():
    global runtime, body, normals, head
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    runtime = feet.previous.Runtime()
    body, normals = feet.previous.load_model('conditioned')
    selection = read(RESULTS/'selection.json')
    head = load_checkpoint(selection['variants'][selection['selected']]['representative'])
    preceding.HERE = HERE


def replay(job):
    row, asset = job
    with np.load(preceding.reference(row)/'mesh.npz') as stored:
        joints = torch.tensor(stored['joints_m'])
    outputs = []
    for look in STYLES:
        folder = preceding.case_dir(row,look)
        reg = read(folder/'registration.json')
        cameras = sorted(read(folder/'cameras.json'),key=lambda r:r['id'])
        cameras = feet.local_cameras(cameras,reg['world_from_furniture'])
        for rig, order in enumerate(TRIPLES):
            triple = [cameras[i] for i in order]
            sample = feet.inputs(runtime,body,normals,folder,triple,asset)
            sample['asset'] = asset
            logits,raw,target = readings(head,sample)
            pose,shift,checks = baseline_fit(runtime,sample,logits,raw)
            projected = torch.stack([feet.base.shared.lift.camera_vector(cam) for cam in triple])
            outputs.append(dict(id=row['id'],family=row['family'],action=row['action'],look=look,view=rig,
                                truth=[row['height_mm'][s] for s in ('left','right')],
                                entry=estimate_post(runtime,pose,shift,sample,joints,projected,checks)))
    return outputs


def audit(workers):
    primary_path = RESULTS/'blind.json'
    blind = read(primary_path)
    assert blind['selection_sha256'] == digest(RESULTS/'selection.json')
    rows = read(HERE/'references/view_test.json')['examples']
    assets = {name: feet.geometry(HERE/'furniture'/name) for name in {x['furniture'] for x in rows}}
    outputs = []
    with ProcessPoolExecutor(max_workers=workers,initializer=initialize) as pool:
        for batch in pool.map(replay,((x,assets[x['furniture']]) for x in rows),chunksize=1):
            outputs.extend(batch)
            if len(outputs)%64==0:
                print('individual triplets replayed',len(outputs),'/',len(rows)*4,flush=True)
    summary = summarize(outputs,'entry','feet')
    entry = {(x['id'],x['look'],x['view']):x['entry'] for x in outputs}
    differences = []
    for item in blind['cases']:
        after = entry[item['id'],item['look'],item['view']]
        earlier = item[blind['selected']]
        change = max(abs(a-b) for a,b in zip(earlier['feet'],after['feet'],strict=True))
        state_change = any((a>8.)!=(b>8.) for a,b in zip(earlier['feet'],after['feet'],strict=True))
        differences.append((change,state_change))
    baseline = blind['reports']['current']['mesh']
    gates = dict(near=summary['near_lift_recall']>=.8, both_sides=min(summary['low_recall_lr'])>=.7,
                 false_positive=summary['false_lift']<=.05, large=summary['large_recall']>=.95,
                 joint_pose=summary['body_mm']<=baseline['body_mm']+1.,
                 foot_height=summary['height_mae_mm']<=baseline['height_mae_mm'],
                 pose_correct=summary['pose_correct']>baseline['pose_correct'],
                 physical=summary['physical']==len(outputs), camera_pair=summary['both_correct']>baseline['both_correct'])
    write(RESULTS/'entry_audit.json',dict(blind_sha256=digest(primary_path), summary=summary, gates=gates,
          maximum_difference_mm=max(x[0] for x in differences), state_changes=sum(x[1] for x in differences),
          recommended=blind['recommended'] if all(gates.values()) else 'current', cases=outputs))
    print('entry gates',gates,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers',type=int,default=10)
    audit(parser.parse_args().workers)
