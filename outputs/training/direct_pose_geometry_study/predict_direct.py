"""Export the single mesh predicted by one evaluated group from a calibrated triplet."""
import argparse
from pathlib import Path

import torch

from direct_model import BASE, HERE, RESULTS, digest, feet, loaded, model_inputs, read, write, decode


@torch.no_grad()
def predict(case,furniture,destination,group):
    output=destination.resolve()
    if output.exists() or not output.is_relative_to(feet.PROJECT):
        raise ValueError('Choose a new output folder inside Azimuth')
    asset=feet.geometry(furniture)
    registration=read(case/'registration.json')
    cameras=sorted(read(case/'cameras.json'),key=lambda x:x['id'])
    if registration['furniture']!=asset['id'] or asset['kind'] not in ('bench','bed'):
        raise ValueError('Expected the registered rigid bench or bed bundle')
    if len(cameras)!=3 or len({x['id'] for x in cameras})!=3:
        raise ValueError('Expected three distinct calibrated images')
    cameras=feet.local_cameras(cameras,registration['world_from_furniture'])
    selection=RESULTS/'selection.json'
    report=read(RESULTS/'blind.json')
    assert report['weights_sha256']==digest(selection)
    runtime,source,normal=model_inputs()
    model=loaded(source,read(selection)['results'][group]['representative'],group)
    features=runtime.tokens(case,cameras,asset)
    q,t,raw=decode(model,features[None],normal)
    pose,translation=q[0],t[0]
    checks,_=runtime.measurement(pose,translation,asset)
    gap=BASE.seat_gap(checks)
    passed=BASE.clear(checks) and gap is not None and -.1<=gap<=5.
    BASE.base.shared.lift.export(output,runtime.body,pose,translation)
    write(output/'registration.json',registration)
    write(output/'checks.json',dict(group=group,passed=passed,collision_free=BASE.clear(checks),
          seat_supported=gap is not None and -.1<=gap<=5.,raw_69=raw[0].tolist(),geometry=checks))
    return passed


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case',type=Path,required=True)
    parser.add_argument('--furniture',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--group',choices=('A','B','C'),required=True)
    args=parser.parse_args()
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    success=predict(args.case,args.furniture,args.output,args.group)
    print('direct mesh geometry passed',success,flush=True)
    raise SystemExit(0 if success else 2)
