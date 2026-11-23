"""Audit model selection, fresh meshes, and the geometry score receipts."""
import numpy as np
import torch

from foot_model import HERE, PROJECT, RESULTS, previous, read, write
from train_feet import HASH, data_audit
from azimuth.body import load_pose


def main():
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    counts = {}
    for receipt in ('development_sha256.json','acceptance_sha256.json'):
        files = read(RESULTS/receipt)
        for relative,stamp in files.items():
            assert HASH(PROJECT/relative)==stamp,relative
        counts[receipt] = len(files)
    checkpoint = read(RESULTS/'head_selection.json')
    for mode in ('low','high'):
        folder = RESULTS/mode
        history = read(folder/'history.json')
        assert [row['step'] for row in history]==[100,200,300,400]
        assert min(history,key=lambda row:row['score'])==checkpoint['validation'][mode]
        assert HASH(folder/'weights.pt')==read(folder/'training.json')['sha256']
    assert min(checkpoint['validation'],key=lambda mode:checkpoint['validation'][mode]['score'])==checkpoint['selected']
    scores = read(RESULTS/'foot_evidence.json')
    assert scores['selection_sha256']==HASH(RESULTS/'head_selection.json')
    for split in ('test','fresh'):
        assert all(row['all']['feet']==120 for row in scores['groups'][split].values())
    runtime = previous.Runtime()
    _,cases,assets = data_audit('fresh')
    identities = set()
    with torch.no_grad():
        for item in cases:
            ref = HERE/'references/cases'/item['id']/'reference'
            q,t = load_pose(ref/'pose.npz')
            point = q.tobytes()+t.tobytes()
            assert point not in identities
            identities.add(point)
            q,t = torch.from_numpy(q),torch.from_numpy(t)
            asset = assets[item['furniture']]
            check,_ = runtime.measurement(q,t,asset)
            assert previous.clear(check) and -.1<=previous.seat_gap(check)<=5.
            feet = previous.foot_heights(check)
            target = torch.tensor([item['height_mm'][side] for side in ('left','right')])
            torch.testing.assert_close(feet,target,atol=.01,rtol=0.)
            vertices,joints = runtime.body(q,t)
            with np.load(ref/'mesh.npz',allow_pickle=False) as mesh:
                np.testing.assert_allclose(vertices,mesh['vertices'],atol=2e-6,rtol=0.)
                np.testing.assert_allclose(joints,mesh['joints_m'],atol=2e-6,rtol=0.)
    physical = read(RESULTS/'physical_evaluation.json')
    assert len(physical['cases'])==60
    for variant in ('legacy','stable','foot_guided'):
        summary = physical['summary'][variant]['all']
        assert summary['collision_free']==sum(r[variant]['collision_free'] for r in physical['cases'])
        assert summary['supported']==sum(r[variant]['supported'] for r in physical['cases'])
    verdict = read(RESULTS/'decision.json')
    assert verdict['recommended']==('foot_guided' if all(verdict['gates'].values()) else 'legacy')
    stability = read(RESULTS/'stability.json')
    assert len(stability['cases'])==8 and all(len(r['variants'])==4 for r in stability['cases'])
    info = dict(sealed_files=counts,reference_meshes=len(identities),weights_verified=True,decision=verdict,variants_checked=32)
    write(HERE/'verification.json',info)
    print(info,flush=True)


if __name__=='__main__':
    main()
