"""Reconstruct a calibrated seated triplet using one of the evaluated study combinations."""
import argparse
from pathlib import Path

import torch

from data import HERE, digest, feet, read, write
from solve import baseline_fit, refine
from train import RESULTS, load_new


def reconstruct(folder, asset_folder, destination, mode=None):
    output = destination.resolve()
    if output.exists() or not output.is_relative_to(feet.PROJECT):
        raise ValueError('Choose a new destination inside Azimuth')
    asset = feet.geometry(asset_folder)
    if asset['kind'] not in ('bench', 'bed'):
        raise ValueError('Expected a registered bench or bed-edge bundle')
    placement = read(folder / 'registration.json')
    if placement['furniture'] != asset['id']:
        raise ValueError('Registration and furniture differ')
    cameras = sorted(read(folder / 'cameras.json'), key=lambda x: x['id'])
    if len(cameras) != 3 or len({x['id'] for x in cameras}) != 3:
        raise ValueError('Expected three distinct calibrated views')
    if any((x['width'], x['height']) != (512, 384) for x in cameras):
        raise ValueError('Expected 512×384 camera images')
    records = feet.local_cameras(cameras, placement['world_from_furniture'])
    lock = read(RESULTS / 'policy.json')
    selection = read(RESULTS / 'selection.json')
    if digest(RESULTS / 'selection.json') != lock['network_selection'] or digest(HERE / 'solve.py') != lock['solver']:
        raise ValueError('The network and solver must match the validation records')
    if mode is None:
        assessment = read(RESULTS / 'blind.json')
        if digest(RESULTS / 'policy.json') != assessment['policy_sha256']:
            raise ValueError('The policy must match the acceptance test')
        mode = assessment['recommended']
    runtime = feet.previous.Runtime()
    body, normal = feet.previous.load_model('conditioned')
    sample = feet.inputs(runtime, body, normal, folder, records, asset)
    sample['asset'] = asset
    head = load_new(selection['selected']) if mode in ('training_only', 'both') else feet.load_head('low')
    with torch.no_grad():
        logits, height = head(sample['low'][None], sample['camera'][None], sample['prior'][None])
    if mode in ('solver_only', 'both'):
        result = refine(runtime, sample, logits[0], height[0], lock['selected'])
    else:
        result = baseline_fit(runtime, sample, logits[0], height[0])
    feet.base.shared.lift.export(output, runtime.body, result.pose, result.translation)
    write(output / 'registration.json', placement)
    checks = dict(**result.checks, mode=mode, mesh_frame='furniture_local',
                  foot_state_probability=logits[0].softmax(-1).tolist(), raw_foot_height_mm=height[0].tolist())
    write(output / 'checks.json', checks)
    return checks


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', type=Path, required=True)
    parser.add_argument('--furniture', type=Path, required=True)
    parser.add_argument('--destination', type=Path, required=True)
    parser.add_argument('--mode', choices=('current', 'training_only', 'solver_only', 'both'))
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    checked = reconstruct(args.case, args.furniture, args.destination, args.mode)
    print({key: checked[key] for key in ('mode', 'collision_free', 'seat_supported', 'method', 'used')}, flush=True)
    raise SystemExit(0 if checked['collision_free'] and checked['seat_supported'] else 2)
