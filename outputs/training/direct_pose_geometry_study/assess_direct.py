"""Blind assessment of each model's first and only SMPL-X output."""
from pathlib import Path
from statistics import mean

import numpy as np
import torch

from direct_data import ARCHIVE, capture, reference
from direct_model import BASE, HERE, RESULTS, DirectPose, digest, loaded, model_inputs, read, write
from train_direct import GROUPS, evaluate, neutrals, summarize


def verify_split(data, selection):
    poses=set()
    cameras=set()
    families=set()
    assets=set()
    for split in ('train','val'):
        for row in read(ARCHIVE/'references'/f'{split}.json')['examples']:
            poses.add(row['reference_sha256']['pose.npz'])
            families.add(row['family'])
            assets.add(row['furniture'])
    for file,changed in selection['receipt'].items():
        p=Path(file)
        assert digest(p)==changed,p
        if p.name=='cameras.json':
            cameras.update(str((x['K'],x['R'],x['t'])) for x in read(p))
    for sample in data.items:
        row=sample['row']
        check=read(reference(HERE,row['id'])/'quality.json')['geometry']
        assert BASE.clear(check) and -.1<=BASE.seat_gap(check)<=5.
        assert row['family'] not in families and row['furniture'] not in assets
        assert row['reference_sha256']['pose.npz'] not in poses
        assert all(str((x['K'],x['R'],x['t'])) not in cameras for x in sample['records'])


def paired_interval(baseline, comparison, field):
    families={}
    for a,b in zip(baseline,comparison,strict=True):
        assert (a['id'],a['look'])==(b['id'],b['look'])
        def value(row):
            if field=='action':
                return int(row['metrics']['good'])
            if field=='contact':
                return int(row['collision_free'] and row['seat_supported'])
            return int(row['complete'])
        families.setdefault(a['family'],[]).append(value(b)-value(a))
    differences=np.array([mean(items) for items in families.values()])
    rng=np.random.default_rng(34812)
    draws=rng.integers(len(differences),size=(2000,len(differences)))
    return dict(mean=float(differences.mean()),interval_95=np.percentile(differences[draws].mean(1),(2.5,97.5)).tolist(),
                families=len(differences))


def report(rows):
    return {'all':summarize(rows),**{name:summarize([x for x in rows if x['look']==name])
                                        for name in ('plain','varied')}}


def assess():
    locked=RESULTS/'selection.json'
    decision=read(locked)
    assert all(digest(HERE/name)==stamp for name,stamp in decision['sealed'].items())
    runtime,source,normals=model_inputs()
    blind=capture(runtime,'blind')
    verify_split(blind,decision)
    neutral=neutrals(blind,HERE)
    networks={'initial':DirectPose(source,False).eval(),
              **{group:loaded(source,decision['results'][group]['representative'],group) for group in GROUPS}}
    complete={}
    for name,net in networks.items():
        # Match the deployed entry: batch size one, with this triplet alone.
        rows=[evaluate(runtime,net,normals,blind,neutral,indices=[index])[0] for index in range(len(blind.items))]
        complete[name]=dict(report=report(rows),cases=rows)
        print(name,complete[name]['report']['all'],flush=True)
    comparisons = {}
    for first,second in (('initial','A'),('A','B'),('B','C')):
        comparisons[f'{first}_to_{second}']={field:paired_interval(complete[first]['cases'],complete[second]['cases'],field)
                                              for field in ('action','contact','both')}
    initial=complete['initial']['report']['all']
    gates={}
    for group in GROUPS:
        test=complete[group]['report']['all']
        gates[group]=dict(rough_with_contact=test['match_contact']>=.90*test['total'],
                         all_physical=test['physical']==test['total'],
                         gain=test['match_contact']>initial['match_contact'])
    passing=[group for group in GROUPS if all(gates[group].values())]
    recommended=min(passing,key=lambda key:complete[key]['report']['all']['wrist_mm']) if passing else None
    write(RESULTS/'blind.json',dict(models=complete, comparisons=comparisons, weights_sha256=digest(locked),
          gates=gates,recommended=recommended,pose_count=len({x['row']['id'] for x in blind.items}),
          reference_receipt=blind.receipt))
    print('qualification',gates,recommended,flush=True)


if __name__=='__main__':
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    assess()
