"""Export a checked reconstruction from one calibrated triplet."""
import argparse
from pathlib import Path

import torch

from dataset import HERE, digest, feet, read, write
from diagnose import previous_balanced, readings
from fit_head import RESULTS, load_checkpoint
from solve import baseline_fit


def reconstruct(case, furniture, destination, mode):
    output = destination.resolve()
    if output.exists() or not output.is_relative_to(feet.PROJECT):
        raise ValueError('Choose a new destination inside Azimuth')
    asset = feet.geometry(furniture)
    if asset['kind'] not in ('bench', 'bed'):
        raise ValueError('Expected a registered bench or bed-edge bundle')
    placement = read(case/'registration.json')
    cameras = sorted(read(case/'cameras.json'), key=lambda item: item['id'])
    if placement['furniture'] != asset['id']:
        raise ValueError('Registration and furniture differ')
    if len(cameras) != 3 or len({x['id'] for x in cameras}) != 3:
        raise ValueError('Expected three distinct calibrated images')
    if any((x['width'], x['height']) != (512, 384) for x in cameras):
        raise ValueError('Expected images at 512×384')
    cameras = feet.local_cameras(cameras, placement['world_from_furniture'])
    choice = RESULTS/'selection.json'
    decision = read(RESULTS/'blind.json')
    assert digest(choice) == decision['selection_sha256']
    mode = mode or decision['recommended']
    if mode == 'selected':
        head = load_checkpoint(read(choice)['selected'])
    elif mode == 'previous_balanced':
        head = previous_balanced()
    else:
        head = feet.load_head('low')
    runtime = feet.previous.Runtime()
    body, normal = feet.previous.load_model('conditioned')
    sample = feet.inputs(runtime, body, normal, case, cameras, asset)
    sample['asset'] = asset
    logits, raw, height = readings(head, sample)
    pose, translation, checks = baseline_fit(runtime, sample, logits, raw)
    feet.base.shared.lift.export(output, runtime.body, pose, translation)
    write(output/'registration.json', placement)
    write(output/'checks.json', dict(**checks, mode=mode, foot_state_probability=logits.softmax(-1).tolist(),
                                     network_height_mm=height.tolist(), raw_foot_height_mm=raw.tolist()))
    return checks


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', type=Path, required=True)
    parser.add_argument('--furniture', type=Path, required=True)
    parser.add_argument('--destination', type=Path, required=True)
    parser.add_argument('--mode', choices=('current', 'previous_balanced', 'selected'))
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    checks = reconstruct(args.case, args.furniture, args.destination, args.mode)
    safe = checks['collision_free'] and checks['seat_supported']
    print('collision and seat checks:', safe, checks['used'], flush=True)
    raise SystemExit(0 if safe else 2)
