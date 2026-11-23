"""Export a checked SMPL-X mesh from either calibrated triplet."""
import argparse
from pathlib import Path

import torch

from study_data import digest, feet, previous_head, read, write
from evaluate_views import readings
from solve import baseline_fit
from train_views import RESULTS, load_checkpoint


def reconstruct(folder, asset_dir, output, mode, rig):
    output = output.resolve()
    if output.exists() or not output.is_relative_to(feet.PROJECT):
        raise ValueError('Choose a new output directory inside Azimuth')
    registration = read(folder/'registration.json')
    furniture = feet.geometry(asset_dir)
    if registration['furniture'] != furniture['id'] or furniture['kind'] not in ('bench','bed'):
        raise ValueError('Specify the registered bench or bed-edge bundle')
    records = sorted(read(folder/'cameras.json'),key=lambda c:c['id'])
    if (len(records) not in (3,6) or len({r['id'] for r in records})!=len(records)
            or any((r['width'],r['height'])!=(512,384) for r in records) or 3*rig >= len(records)):
        raise ValueError('Expected a calibrated triplet or two distinct triplets at 512×384')
    records = feet.local_cameras(records[3*rig:3*rig+3], registration['world_from_furniture'])
    choice_path = RESULTS/'selection.json'
    blind_path = RESULTS/'blind.json'
    blind = read(blind_path)
    assert blind['selection_sha256']==digest(choice_path)
    if mode is None:
        audit = read(RESULTS/'entry_audit.json')
        if audit['blind_sha256'] != digest(blind_path):
            raise ValueError('Standalone replay must match the frozen blind assessment')
        mode = audit['recommended']
    if mode=='current':
        head = feet.load_head('low')
    elif mode=='previous':
        head = previous_head()
    else:
        head = load_checkpoint(read(choice_path)['variants'][mode]['representative'])
    runtime = feet.previous.Runtime()
    body,normal = feet.previous.load_model('conditioned')
    sample = feet.inputs(runtime,body,normal,folder,records,furniture)
    sample['asset'] = furniture
    logits, raw, target = readings(head,sample)
    pose,translation,checks = baseline_fit(runtime,sample,logits,raw)
    feet.base.shared.lift.export(output,runtime.body,pose,translation)
    write(output/'registration.json',registration)
    write(output/'checks.json',dict(**checks, camera_ids=[x['id'] for x in records],mode=mode,
                raw_height_mm=raw.tolist(),height_target_mm=target.tolist(),state_probability=logits.softmax(-1).tolist()))
    return checks


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case',type=Path,required=True)
    parser.add_argument('--furniture',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--mode',choices=('current','previous','control','consistent'))
    parser.add_argument('--rig',type=int,choices=(0,1),default=0)
    args=parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    result=reconstruct(args.case,args.furniture,args.output,args.mode,args.rig)
    print(result['used'],result['collision_free'],result['seat_supported'],flush=True)
    raise SystemExit(0 if result['collision_free'] and result['seat_supported'] else 2)
