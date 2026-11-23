"""Blind paired-view audit of the frozen control and consistency checkpoints."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from time import perf_counter

import numpy as np
import torch

from study_data import HERE, PREVIOUS, STYLES, TRIPLES, digest, feet, fingerprints, preceding, previous_head, read, source, using_fresh, write
from evaluate_feet import estimate_post
from fit_head import score_heights
from solve import baseline_fit
from train_views import ARMS, RESULTS, load_checkpoint


def initialize():
    global runtime, body, normal, heads
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    runtime = feet.previous.Runtime()
    body, normal = feet.previous.load_model('conditioned')
    frozen = read(RESULTS/'selection.json')
    heads = {'current': feet.load_head('low'), 'previous': previous_head(),
             **{arm: load_checkpoint(frozen['variants'][arm]['representative']) for arm in ARMS}}
    preceding.HERE = HERE


def readings(net, sample):
    with torch.no_grad():
        logits, height = net(sample['low'][None], sample['camera'][None], sample['prior'][None])
    return logits[0], height[0], feet.planted_heights(logits, height)[0]


def evaluate(task):
    row, asset = task
    with np.load(preceding.reference(row)/'mesh.npz') as archive:
        joints = torch.tensor(archive['joints_m'])
    results = []
    for look in STYLES:
        for rig, sample in enumerate(preceding.loaded_inputs(runtime,body,normal,row,look,asset,TRIPLES)):
            cameras = torch.stack([feet.base.shared.lift.camera_vector(cam) for cam in sample['records']])
            result = dict(id=row['id'], family=row['family'], action=row['action'], furniture=asset['id'],
                          kind=asset['kind'], look=look, view=rig, truth=sample['target'].tolist())
            proposals = {}
            for arm, net in heads.items():
                logits, raw, target = readings(net,sample)
                key = tuple((target*5).round().tolist())
                if key not in proposals:
                    proposals[key] = baseline_fit(runtime,sample,logits,raw)
                pose, shift, checks = proposals[key]
                result[arm] = dict(**estimate_post(runtime,pose,shift,sample,joints,cameras,checks),
                    network=target.tolist(), raw_height=raw.tolist(), probability=logits.softmax(-1).tolist(),
                    floor_penetration_mm=checks['final']['ground_penetration_mm'],
                    furniture_penetration_mm=checks['final']['maximum_sampled_penetration_mm'],
                    seat_gap_mm=feet.previous.seat_gap(checks['final']), route=checks['used'])
            results.append(result)
    return results


def slots(rows):
    data = {}
    for i, row in enumerate(rows):
        data.setdefault((row['id'], row['look']), {})[row['view']] = i
    assert len(data)*2 == len(rows) and all(set(pair)=={0,1} for pair in data.values())
    return torch.tensor([(pair[0],pair[1]) for pair in data.values()])


def summarize(rows, model, field):
    truth = torch.tensor([row['truth'] for row in rows])
    estimate = torch.tensor([row[model][field] for row in rows])
    actual = (estimate > 8.)
    matched = (actual == (truth > 8.)).all(-1)
    a,b = slots(rows).unbind(1)
    masks = {'flat':truth<=8., 'low':(truth>8.) & (truth<=14.), 'near':(truth>8.) & (truth<=20.), 'large':truth>20.}
    counts = {name:list(zip((mask & actual).sum(0).tolist(),mask.sum(0).tolist(),strict=True))
              for name,mask in masks.items()}
    by_lift = {}
    for label in ('ground','small_left','small_right'):
        choose = torch.tensor([rows[i]['action'] == label or label == 'ground' and rows[i]['action'] in ('base','reach')
                               for i in a.tolist()])
        by_lift[label] = [int((matched[a[choose]] & matched[b[choose]]).sum()), int(choose.sum())]
    metrics = dict(**score_heights(estimate,truth), counts_lr=counts, rows=len(rows), pose_correct=int(matched.sum()),
                   pairs=len(a), both_correct=int((matched[a] & matched[b]).sum()),
                   flips=int((actual[a] != actual[b]).any(-1).sum()), paired_height_mm=float((estimate[a]-estimate[b]).abs().mean()),
                   both_correct_by_action=by_lift)
    if field=='feet':
        metrics.update(physical=sum(row[model]['supported'] for row in rows),
                       body_mm=float(np.mean([row[model]['body_mm'] for row in rows])))
    return metrics


def intervals(rows):
    def match(row, mode):
        return all((x>8.)==(y>8.) for x,y in zip(row[mode]['feet'],row['truth'],strict=True))
    families = []
    for name in sorted({r['family'] for r in rows}):
        group = [r for r in rows if r['family']==name]
        delta = []
        for a,b in slots(group).tolist():
            current = all(match(group[i],'control') for i in (a,b))
            updated = all(match(group[i],'consistent') for i in (a,b))
            delta.append(int(updated)-int(current))
        families.append(np.mean(delta))
    take = np.random.default_rng(82372).integers(len(families),size=(2000,len(families)))
    return np.percentile(np.asarray(families)[take].mean(1),(2.5,97.5)).tolist()


def run(workers):
    clock = perf_counter()
    path = RESULTS/'selection.json'
    choice = read(path)
    assert all(digest(HERE/name)==sealed for name,sealed in choice['sealed'].items())
    assert digest(PREVIOUS/'results/selection.json')==choice['previous_selection_sha256']
    assert digest(PREVIOUS/'captures/train.json')==choice['train_capture_sha256']
    blind = fingerprints(HERE,'view_test')
    for root,split in [(HERE,'view_val'),*((PREVIOUS,s) for s in ('train','val','test','pilot'))]:
        assert all(x.isdisjoint(y) for x,y in zip(blind,fingerprints(root,split),strict=True))
    with using_fresh('view_test'):
        references,assets,audit = source.validate('view_test')
    rows = []
    with ProcessPoolExecutor(max_workers=workers,initializer=initialize) as pool:
        jobs = ((row,assets[row['furniture']]) for row in references)
        for batch in pool.map(evaluate,jobs,chunksize=1):
            rows.extend(batch)
            if len(rows)%32==0:
                print('blind reconstructed',len(rows),'/',len(references)*4,flush=True)
    reports = {}
    for arm in ('current','previous',*ARMS):
        reports[arm] = {'network':summarize(rows,arm,'network'), 'mesh':summarize(rows,arm,'feet'),
                        **{kind:summarize([r for r in rows if r['kind']==kind],arm,'feet') for kind in ('bench','bed')}}
    selected = reports[choice['selected']]['mesh']
    baseline = reports['current']['mesh']
    control, consistent = (reports[arm]['mesh'] for arm in ARMS)
    gates = dict(near=selected['near_lift_recall']>=.8, both_sides=min(selected['low_recall_lr'])>=.7,
                 false_positive=selected['false_lift']<=.05, large=selected['large_recall']>=.95,
                 joint_pose=selected['body_mm']<=baseline['body_mm']+1., foot_height=selected['height_mae_mm']<=baseline['height_mae_mm'],
                 pose_correct=selected['pose_correct']>baseline['pose_correct'],
                 physical=selected['physical']==len(rows), camera_pair=selected['both_correct']>baseline['both_correct'])
    write(RESULTS/'blind.json',dict(selected=choice['selected'], recommended=choice['selected'] if all(gates.values()) else 'current',
          gates=gates, reports=reports, cases=rows, audit=audit, cross_view_delta=consistent['both_correct']-control['both_correct'],
          cross_view_delta_ci=intervals(rows), selection_sha256=digest(path), elapsed_seconds=perf_counter()-clock))
    print('gates',gates,'paired-correct delta',consistent['both_correct']-control['both_correct'],flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers',type=int,default=8)
    run(parser.parse_args().workers)
