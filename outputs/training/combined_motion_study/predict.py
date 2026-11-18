"""Reconstruct a calibrated triplet using this study's verified model decision."""
import argparse
from pathlib import Path

import torch

from run_study import PROJECT, RESULTS, Refiner, base, digest, load_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case',type=Path,required=True)
    parser.add_argument('--destination',type=Path,required=True)
    args = parser.parse_args()
    output = args.destination.resolve()
    if output.exists() or not output.is_relative_to(PROJECT):
        parser.error('Choose a new output directory inside Azimuth')
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    outcome = base.read(RESULTS/'outcome.json')
    if digest(RESULTS/'decision.json')!=outcome['decision_sha256']:
        raise ValueError('The validated model decision has changed')
    name = outcome['recommended']
    refiner = Refiner()
    refiner.model,refiner.normal = load_model(name)
    checks = refiner.predict(args.case,output)
    print(dict(model=name,collision_free=checks['collision_free'],seat_supported=checks['seat_supported']),flush=True)
    return 0 if checks['collision_free'] else 2


if __name__=='__main__':
    raise SystemExit(main())
