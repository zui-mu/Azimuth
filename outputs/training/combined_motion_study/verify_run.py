"""Verify numeric pose labels, paired actions, and the frozen training results."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256

import numpy as np
import torch

from run_study import HERE, PROJECT, RESULTS, PRIOR, Refiner, base, digest, new_rows, clear, seat_gap


def numeric_pose(path):
    q,t = base.shared.load_pose(path)
    return sha256(q.tobytes()+t.tobytes()).digest()


@torch.no_grad()
def verify_references(parts):
    refiner = Refiner()
    original = [(base.S,base.rows(role)) for role in ('train','val','test')]
    original.append((PRIOR,base.read(PRIOR/'references/examples.json')['examples']))
    used = set()
    for root,rows in original:
        for row in rows:
            path = root/'references/cases'/row['id']/'reference/pose.npz'
            used.add(numeric_pose(path))
    counts = {}
    for role in parts:
        counters = Counter()
        families = defaultdict(dict)
        rows = new_rows(role)
        for row in rows:
            folder = HERE/'references/cases'/row['id']/'reference'
            stamp = numeric_pose(folder/'pose.npz')
            assert stamp not in used,row['id']
            used.add(stamp)
            pose,position = base.shared.load_pose(folder/'pose.npz')
            check,joints,vertices = refiner.measure(torch.tensor(pose),torch.tensor(position))
            assert clear(check) and -.1<=seat_gap(check)<=5.
            with np.load(folder/'mesh.npz') as saved:
                np.testing.assert_allclose(saved['vertices'],vertices.numpy(),atol=2e-6,rtol=0.)
                np.testing.assert_allclose(saved['joints_m'],joints.numpy(),atol=2e-6,rtol=0.)
                np.testing.assert_array_equal(saved['faces'],refiner.body.faces)
            actual = {side:min(gaps.values()) for side,gaps in check['feet_gap_mm'].items()}
            for side,expected in row['height_mm'].items():
                assert abs(actual[side]-expected)<.01
            state = [side for side,height in actual.items() if height>8.]
            action = row['action']
            home = row['arm']
            if action.startswith('combined'):
                expected = home if action=='combined_same' else ('right' if home=='left' else 'left')
                assert state==[expected]
                counters[f'{home}_arm_{expected}_foot'] += 1
            elif action in ('left','right'):
                assert state==[action]
            else:
                assert not state
            families[row['family']][action] = (pose,home)
        arm_joints = {'left':[16,18,20],'right':[17,19,21]}
        for family in families.values():
            reach,hand = family['reach']
            for action in ('combined_same','combined_opposite'):
                np.testing.assert_array_equal(family[action][0][arm_joints[hand]],reach[arm_joints[hand]])
        counts[role] = dict(replayed=len(rows),combinations=dict(counters))
    return counts


def verify_results():
    frozen = base.read(RESULTS/'outcome.json')
    assert digest(RESULTS/'decision.json')==frozen['decision_sha256']
    for seal in ('development_sha256.json','blind_sha256.json'):
        for relative,stamp in base.read(RESULTS/seal).items():
            assert digest(PROJECT/relative)==stamp,relative
    for mode,expected in (('control',(4800,0,96,0)),('expanded',(2400,2400,96,108))):
        meta = base.read(RESULTS/mode/'training.json')
        assert tuple(meta[k] for k in ('old_draws','new_draws','seen_old','seen_new'))==expected
        assert digest(RESULTS/mode/'weights.pt')==meta['sha256']
        assert [r['step'] for r in base.read(RESULTS/mode/'history.json')]==[200,400,600]
    demo = HERE/'demo/reconstruction'
    checks = base.read(demo/'checks.json')
    assert checks['collision_free']==clear(checks['final'])
    with np.load(demo/'mesh.npz') as mesh:
        assert mesh['vertices'].shape==(10475,3) and mesh['faces'].shape==(20908,3)
        assert np.isfinite(mesh['vertices']).all()
    return dict(recommended=frozen['recommended'],verified_sampling=True,verified_demo=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--development-only',action='store_true')
    options = parser.parse_args()
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    roles = ('expanded','devel') if options.development_only else ('expanded','devel','blind')
    report = dict(references=verify_references(roles))
    if not options.development_only:
        report.update(verify_results())
    base.write(HERE/('development_reference_audit.json' if options.development_only else 'verification.json'),report)
    print(report,flush=True)
