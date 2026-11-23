"""Replay the reference surfaces and audit the checkpoint comparisons."""
import json
import importlib.util

import numpy as np
import torch

from furniture import HERE, PROJECT, geometry, read, write, local_cameras
from predict import Runtime, clear, foot_heights, seat_gap, RESULTS
from azimuth.body import load_pose

spec = importlib.util.spec_from_file_location('multifurniture_results',HERE/'run_study.py')
study = importlib.util.module_from_spec(spec)
spec.loader.exec_module(study)


def verify_references(runtime,split):
    paths, assets = study.audit(split)
    items = study.rows(HERE,split)
    bundles = {name:geometry(HERE/'furniture'/name) for name in assets}
    identities = set()
    with torch.no_grad():
        for item in items:
            asset = bundles[item['furniture']]
            folder = HERE/'references/cases'/item['id']/'reference'
            pose,position = load_pose(folder/'pose.npz')
            stamp = (pose.tobytes(),position.tobytes())
            assert stamp not in identities,item['id']
            identities.add(stamp)
            pose = torch.from_numpy(pose)
            translation = torch.from_numpy(position)
            check,joints = runtime.measurement(pose,translation,asset)
            assert clear(check) and -.1<=seat_gap(check)<=5.
            feet = foot_heights(check)
            assert {s for s,h in zip(('left','right'),feet,strict=True) if h>8.} == (
                {item['lifted_side']} if item['lifted_side'] else set())
            expected = torch.tensor([item['height_mm'][s] for s in ('left','right')])
            torch.testing.assert_close(feet,expected,rtol=0.,atol=.01)
            with np.load(folder/'mesh.npz',allow_pickle=False) as stored:
                vertices,_ = runtime.body(pose,translation)
                np.testing.assert_allclose(vertices.numpy(),stored['vertices'],rtol=0.,atol=2e-6)
                np.testing.assert_allclose(joints.numpy(),stored['joints_m'],rtol=0.,atol=2e-6)
                np.testing.assert_array_equal(stored['faces'],runtime.body.faces)
    return dict(files=len(paths),poses=len(items),assets=sorted(assets)),identities


def verify_results():
    for receipt in ('development_sha256.json','acceptance_sha256.json'):
        for file,stamp in read(RESULTS/receipt).items():
            assert study.digest(PROJECT/file)==stamp,file
    for mode in ('mixed','conditioned'):
        folder = RESULTS/mode
        info = read(folder/'training.json')
        trained = read(folder/'history.json')
        assert len(trained)==3 and trained[-1]['step']==600
        assert study.digest(folder/info['weights'])==info['sha256']
        assert info['chair_draws']==info['new_draws']==2400
    results = read(RESULTS/'evaluation.json')
    for name,current in results.items():
        folds = {'chair':48,'furniture':60}
        for fold,n in folds.items():
            entries = current[fold]['cases']
            assert len(entries)==n
            final = current[fold]['summary']['all']['after']
            assert final['collision_free']==sum(r['after']['collision_free'] for r in entries)
            assert final['seated']==sum(r['after']['collision_free'] and r['after']['seat'] for r in entries)
    verdict = read(RESULTS/'decision.json')
    return dict(recommended=verdict['recommended'],assessed=sorted(results))


def verify_registration():
    for name in ('bench_train_low','bed_train_low'):
        sample = HERE/'smoke'/name/'input'
        scheduled = read(sample/'registration.json')
        world = read(sample/'cameras.json')
        recovered = local_cameras(world,scheduled['world_from_furniture'])
        original = read(HERE/'captures/plain/cases'/f'{name}_01_base'/'views/cameras.json')[::2]
        for first,second in zip(recovered,original,strict=True):
            np.testing.assert_allclose(first['R'],second['R'],atol=1e-11,rtol=0.)
            np.testing.assert_allclose(first['t'],second['t'],atol=1e-11,rtol=0.)


if __name__=='__main__':
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    verify_registration()
    seen = set()
    runtime = Runtime()
    audit_results = {}
    for split in ('train','val','test'):
        result,poses = verify_references(runtime,split)
        assert not (seen&poses)
        seen.update(poses)
        audit_results[split] = result
    verified = dict(splits=audit_results,registration=True,**verify_results())
    write(HERE/'verification.json',verified)
    print(json.dumps(verified),flush=True)
