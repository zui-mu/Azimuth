"""Reconstruct a seated body with optional trained per-foot image evidence."""
import argparse
from pathlib import Path

import torch

from foot_model import HERE, PROJECT, RESULTS, base, geometry, inputs, load_head, local_cameras, planted_heights, previous, read, write
from stable_fit import fit
import guarded


def predict(folder,asset_folder,destination,mode):
    output = destination.resolve()
    if output.exists() or not output.is_relative_to(PROJECT):
        raise ValueError('Use a new destination inside Azimuth')
    asset = geometry(asset_folder)
    placement = read(folder/'registration.json')
    if placement['furniture']!=asset['id']:
        raise ValueError('Registration points to a different furniture instance')
    records = sorted(read(folder/'cameras.json'),key=lambda item:item['id'])
    if (len(records)!=3 or len({r['id'] for r in records})!=3
            or any((r['width'],r['height'])!=(512,384) for r in records)):
        raise ValueError('Expected three distinct 512x384 calibrated views')
    records = local_cameras(records,placement['world_from_furniture'])
    runtime = previous.Runtime()
    model,normal = previous.load_model('conditioned')
    sample = inputs(runtime,model,normal,folder,records,asset)
    p,t = sample['q'],sample['t']
    token,contact = sample['tokens'],sample['contact']
    decision = read(RESULTS/'head_selection.json')
    head_mode = decision['selected']
    head = load_head(head_mode)
    with torch.no_grad():
        logits,raw_height = head(sample[head_mode][None],sample['camera'][None],sample['prior'][None])
        target = planted_heights(logits,raw_height)[0]
    if mode=='legacy':
        pose,position,checks = runtime.refine(p,t,token,asset,contact)
    elif mode=='guarded':
        pose,position,checks = guarded.refine(runtime,p,t,token,asset,contact,target)
    else:
        pose,position,checks = fit(runtime,p,t,token,asset,contact,height=target if mode=='foot_guided' else None)
    base.shared.lift.export(output,runtime.body,pose,position)
    write(output/'registration.json',placement)
    write(output/'checks.json',dict(**checks,mode=mode,head=head_mode,mesh_frame='furniture_local',
        foot_prediction_mm=target.tolist(),foot_state_probability=logits.softmax(-1)[0].tolist()))
    return checks


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case',type=Path,required=True)
    parser.add_argument('--furniture',type=Path,required=True)
    parser.add_argument('--destination',type=Path,required=True)
    parser.add_argument('--mode',choices=('legacy','stable','foot_guided','guarded'))
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    mode = args.mode or read(RESULTS/'decision.json')['recommended']
    result = predict(args.case,args.furniture,args.destination,mode)
    print({k:result[k] for k in ('collision_free','seat_supported','method')},flush=True)
    raise SystemExit(0 if result['collision_free'] else 2)
