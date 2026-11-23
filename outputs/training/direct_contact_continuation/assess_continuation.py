"""Compare direct C outputs on new cases and replay original holdout as regression."""
from pathlib import Path

import torch

from continue_contact import HERE, PRIOR, PROFILES, RESULTS, checkpoint, data_module, digest, loaded, model_inputs, original, read, write
from assess_direct import paired_interval, report
from direct_data import labels
from direct_model import BASE


def blind_inputs(runtime, root):
    previous=data_module.HERE
    data_module.HERE=root
    try:
        data=data_module.capture(runtime,'blind')
    finally:
        data_module.HERE=previous
    manifest=read(root/'references/blind.json')['examples']
    references={row['id']:row for row in manifest}
    neutral={row['family']:labels(root,row)[2] for row in manifest if row['action']=='base'}
    for item in data.items:
        row=references[item['row']['id']]
        path=data_module.reference(root,row['id'])
        check=read(path/'quality.json')['geometry']
        assert BASE.clear(check) and -.1<=BASE.seat_gap(check)<=5.
    return data,neutral


def check_isolation(previous, fresh):
    def fingerprints(rows):
        return ({row['family'] for row in rows}, {row['furniture'] for row in rows},
                {row['reference_sha256']['pose.npz'] for row in rows})

    def rigs(items):
        return {str((c['K'],c['R'],c['t'])) for item in items for c in item['records']}

    new=fingerprints([x['row'] for x in fresh.items])
    assert all(not(a & b) for a,b in zip(new,fingerprints([x['row'] for x in previous.items]),strict=True))
    for split in ('train','val'):
        manifest=read(data_module.ARCHIVE/'references'/f'{split}.json')['examples']
        assert all(not(a & b) for a,b in zip(new,fingerprints(manifest),strict=True))
    assert not (rigs(previous.items) & rigs(fresh.items))
    sealed=read(PRIOR/'results/selection.json')['receipt']
    earlier=set()
    for file,stamp in sealed.items():
        p=Path(file)
        assert digest(p)==stamp,p
        if p.name=='cameras.json':
            earlier.update(str((x['K'],x['R'],x['t'])) for x in read(p))
    assert not(earlier & rigs(fresh.items))


def compare(runtime, models, normal, data, neutral):
    result={}
    for name,net in models.items():
        rows=[original.evaluate(runtime,net,normal,data,neutral,indices=[i])[0] for i in range(len(data.items))]
        result[name]=dict(report=report(rows),cases=rows)
        print(name,result[name]['report']['all'],flush=True)
    return result


def main():
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    choice=RESULTS/'selection.json'
    selections=read(choice)
    for path,value in selections['sealed'].items():
        assert digest(HERE/path)==value
    origin=PRIOR/'results/selection.json'
    assert digest(origin)==selections['source_selection_sha256']
    old=read(origin)
    runtime,source,normals=model_inputs()
    replay,replay_neutral=blind_inputs(runtime,PRIOR)
    fresh,fresh_neutral=blind_inputs(runtime,HERE)
    check_isolation(replay,fresh)
    models={'C':loaded(source,old['results']['C']['representative'],'C'),
            **{name:checkpoint(source,selections['profiles'][name]['representative']) for name in PROFILES}}
    print('new test',flush=True)
    blind=compare(runtime,models,normals,fresh,fresh_neutral)
    print('old blind regression',flush=True)
    regression=compare(runtime,models,normals,replay,replay_neutral)
    baseline=read(PRIOR/'results/blind.json')['models']['C']['cases']
    for a,b in zip(baseline,regression['C']['cases'],strict=True):
        assert (a['id'],a['look'],a['complete'],a['collision_free'],a['seat_supported'])==(
                b['id'],b['look'],b['complete'],b['collision_free'],b['seat_supported'])
    gates={}
    prior=blind['C']['report']['all']
    comparisons={}
    for name in PROFILES:
        updated=blind[name]['report']['all']
        gates[name]=dict(rough_with_contact=updated['match_contact']>=.9*updated['total'],
                         all_physical=updated['physical']==updated['total'],
                         gain=updated['match_contact']>prior['match_contact'])
        comparisons[name]={field:paired_interval(blind['C']['cases'],blind[name]['cases'],field)
                           for field in ('action','contact','both')}
    passing=[name for name in PROFILES if all(gates[name].values())]
    default=max(passing,key=lambda name:blind[name]['report']['all']['match_contact']) if passing else None
    write(RESULTS/'evaluation.json',dict(blind=blind,regression=regression,gates=gates,comparisons=comparisons,
          selected=default, selection_sha256=digest(choice),blind_records=fresh.receipt))
    print('qualification',gates,default,flush=True)


if __name__=='__main__':
    main()
