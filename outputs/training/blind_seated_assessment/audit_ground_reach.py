"""Run the project Blender triangle QA on each newly authored reference."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', type=Path, required=True)
    parser.add_argument('--references', type=Path, required=True)
    args = parser.parse_args(sys.argv[sys.argv.index('--') + 1:])
    sys.path.insert(0, str(args.project/'code/blender'))
    from audit_pose_surfaces import assess_surfaces

    with np.load(args.project/'model/smplx/SMPLX_NEUTRAL.npz', allow_pickle=False) as neutral:
        weights = neutral['weights']
    manifest = json.loads((args.references/'manifest.json').read_text(encoding='utf-8'))
    result = {}
    for case in manifest['cases']:
        with np.load(args.references/case['mesh'], allow_pickle=False) as mesh:
            audit = assess_surfaces(mesh['vertices'], mesh['faces'], weights)
        result[case['pose_id']] = audit
        print(case['pose_id'], audit['targeted_surface_pair_intersections'], flush=True)
    summary = {'method':'Project Blender BVH with local exact separating-axis tests',
               'scope':'Distal arms against torso, legs and opposite arm; opposite-leg regions',
               'poses':result,
               'all_targeted_pairs_clear':all(not row['targeted_surface_pair_intersections'] for row in result.values())}
    (args.references/'blender_triangle_audit.json').write_text(json.dumps(summary, indent=2)+'\n', encoding='utf-8')
    if not summary['all_targeted_pairs_clear']:
        raise ValueError('Targeted reference surface intersections detected')


if __name__ == '__main__':
    main()
