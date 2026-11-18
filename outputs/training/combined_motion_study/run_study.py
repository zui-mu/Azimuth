"""Compare same-budget full-body updates on original and crossed-action data."""
import argparse
from itertools import combinations
from pathlib import Path
import sys
from time import perf_counter
from types import SimpleNamespace

import numpy as np
from PIL import Image
import torch

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[2]
REFINEMENT = HERE.with_name('full_body_refinement_study')
PRIOR = HERE.with_name('seated_pose_continuation')
RESULTS = HERE/'results'
sys.path.insert(0,str(REFINEMENT))
from refine import Refiner, base, geometry, clear, seat_gap
import assess as evaluation

SEED = 26111851
STEPS = 600
PARTS = {'expanded':(108,6),'devel':(24,3),'blind':(36,3)}
digest = base.shared.lift.digest


def new_rows(part):
    return sorted(base.read(HERE/'references'/f'{part}.json')['examples'],key=lambda row:row['id'])


def camera_identity(record):
    return np.r_[np.asarray(record['K']).ravel(),np.asarray(record['R']).ravel(),record['t']]


def audit(part):
    pose_count,view_count = PARTS[part]
    manifest = HERE/'references'/f'{part}.json'
    rows = new_rows(part)
    assert len(rows)==pose_count and len({r['id'] for r in rows})==pose_count
    assert len({r['family'] for r in rows})*6==pose_count
    styles = {}
    files = [manifest,HERE/'build_cases.py',HERE/'render_cases.py']
    for row in rows:
        assert row['split']==part
        for filename,stamp in row['reference_sha256'].items():
            path = HERE/'references/cases'/row['id']/'reference'/filename
            assert digest(path)==stamp,path
            files.append(path)
        label = base.read(HERE/'references/cases'/row['id']/'reference/quality.json')
        assert clear(label['geometry']) and -.1<=seat_gap(label['geometry'])<=5.
    for style in base.STYLES:
        folder = HERE/'captures'/style
        plan_path = folder/f'{part}_plan.json'
        report_path = folder/f'{part}_report.json'
        report = base.read(report_path)
        plan = base.read(plan_path)
        assert report['complete'] and report['chair_preserved'] and report['image_count']==pose_count*view_count
        assert report['capture_plan_sha256']==digest(plan_path)
        assert plan['examples_sha256']==digest(manifest)
        records = plan['camera_records']
        styles[style] = records
        assert len(records)==view_count
        files.extend((plan_path,report_path))
        expected = set()
        for row in rows:
            views = folder/'cases'/row['id']/'views'
            camera_file = views/'cameras.json'
            assert base.read(camera_file)==records,camera_file
            files.append(camera_file)
            expected.update((views/record['image']).relative_to(folder).as_posix() for record in records)
        assert expected==set(report['images_sha256'])
        for filename,stamp in report['images_sha256'].items():
            path = folder/filename
            assert digest(path)==stamp,path
            with Image.open(path) as picture:
                assert picture.size==(256,192)
                picture.verify()
            files.append(path)
    assert styles['plain']==styles['varied']
    actual = [camera_identity(c) for c in styles['plain']]
    original = {split:base.read(base.S/'captures/plain/cases'/base.rows(split)[0]['id']/'views/cameras.json')
                for split in ('train','val','test')}
    if part=='expanded':
        assert all(np.allclose(a,camera_identity(b),rtol=0.,atol=1e-10)
                   for a,b in zip(actual,original['train'],strict=True))
    else:
        known = [c for records in original.values() for c in records]
        previous = base.read(PRIOR/'captures/plain/acceptance_plan.json')['camera_records']
        prior_refinement = base.read(REFINEMENT/'captures/plain/fresh_plan.json')['camera_records']
        known.extend(previous+prior_refinement)
        if part=='blind':
            known.extend(base.read(HERE/'captures/plain/devel_plan.json')['camera_records'])
        assert not any(np.allclose(a,camera_identity(c),rtol=0.,atol=1e-9) for a in actual for c in known)
    return files


@torch.no_grad()
def capture(refiner, folder, rows):
    tokens, cameras, poses, positions = [],[],[],[]
    for row in rows:
        case = row['id']
        q,t = base.shared.load_pose(folder/'references/cases'/case/'reference/pose.npz')
        poses.append(q);positions.append(t)
        views = [folder/'captures'/style/'cases'/case/'views' for style in base.STYLES]
        records = sorted(base.read(views[0]/'cameras.json'),key=lambda r:r['id'])
        assert records==sorted(base.read(views[1]/'cameras.json'),key=lambda r:r['id'])
        cameras.append(torch.stack([base.shared.lift.camera_vector(r) for r in records]))
        tokens.append(torch.stack([refiner.tokens(view,records) for view in views]))
    q = torch.tensor(np.asarray(poses));t = torch.tensor(np.asarray(positions))
    return SimpleNamespace(rows=rows,tokens=torch.stack(tokens),cameras=torch.stack(cameras),q=q,t=t,
        joints=base.shared.reconstruct_joints(refiner.body,q,t))


def joined(a,b):
    return SimpleNamespace(rows=a.rows+b.rows,**{key:torch.cat((getattr(a,key),getattr(b,key)))
                             for key in ('tokens','cameras','q','t','joints')})


@torch.no_grad()
def fast(refiner, data, model, normal):
    combined = torch.tensor([row['action'].startswith('combined') for row in data.rows])
    measures = []
    for style in range(len(base.STYLES)):
        q,t,_ = base.decode(model,data.tokens[:,style],normal)
        found = base.shared.reconstruct_joints(refiner.body,q,t)
        error = (found[:,:22]-data.joints[:,:22]).norm(dim=-1).mean(-1)*1000
        measures.append((error.mean().item(),error[combined].mean().item()))
    return {key:float(value) for key,value in zip(('whole_mm','combined_mm'),np.mean(measures,axis=0),strict=True)}


def source_model():
    mode = base.read(geometry.S/'results/decision.json')['selected']
    return geometry.load_model(mode)


def load_model(name):
    model,normal = source_model()
    if name!='source':
        folder = RESULTS/name
        weights = folder/'weights.pt'
        assert digest(weights)==base.read(folder/'training.json')['sha256']
        state = torch.load(weights,weights_only=True,map_location='cpu')
        model.load_state_dict(state['state'])
    return model.eval(),normal


def train():
    started = perf_counter()
    RESULTS.mkdir(exist_ok=False)
    refiner = Refiner()
    body = refiner.body
    files = audit('expanded')+audit('devel')
    old = base.load('train',body,refiner.locator,True)
    extra = capture(refiner,HERE,new_rows('expanded'))
    development = capture(refiner,HERE,new_rows('devel'))
    standard = base.load('val',body,refiner.locator,True)
    model,normal = source_model()
    # Independently compare the reused one-case feature path with old batched encoding.
    first = capture(refiner,base.S,[old.rows[0]])
    torch.testing.assert_close(first.tokens[0],old.tokens[0],atol=1e-5,rtol=1e-5)
    assert not ({r['id'] for r in extra.rows}&{r['id'] for r in old.rows})
    dataset = joined(old,extra)
    with torch.no_grad():
        reference = refiner.mesh.vertices(dataset.q,dataset.t)
    source_mode = base.read(geometry.S/'results/decision.json')['selected']
    source_weights = geometry.S/'results'/source_mode/'weights.pt'
    files += [*old.files,*standard.files,source_weights,base.ENCODER,base.LOWER_ENCODER,
        Path(__file__),HERE/'plan.md',base.S/'full_body.py',geometry.S/'geometry_study.py',
        base.S/'references/examples_train.json',base.S/'references/examples_dev.json']
    base.write(RESULTS/'development_sha256.json',base.shared.shared.signature(PROJECT,files))
    baseline = dict(standard=fast(refiner,standard,model,normal),devel=fast(refiner,development,model,normal))
    base.write(RESULTS/'fast_source.json',baseline)
    print('source',baseline,flush=True)
    triples = torch.tensor(list(combinations(range(6),3)))
    for name in ('control','expanded'):
        folder = RESULTS/name
        folder.mkdir()
        model,_ = source_model()
        model.train()
        rng = torch.Generator().manual_seed(SEED)
        added = torch.Generator().manual_seed(SEED+99)
        optimizer = torch.optim.AdamW(model.parameters(),lr=.00015,weight_decay=.003)
        history = []
        counts = torch.zeros(len(dataset.rows),dtype=torch.long)
        for step in range(1,STEPS+1):
            ix = torch.randint(len(old.rows),(8,),generator=rng)
            styles = (torch.arange(8)%2)[torch.randperm(8,generator=rng)]
            cameras = triples[torch.randint(len(triples),(8,),generator=rng)]
            if name=='expanded':
                # Replace two samples per appearance, keeping the view draw paired.
                for style in range(len(base.STYLES)):
                    ix[torch.where(styles==style)[0][:2]] = torch.randint(len(extra.rows),(2,),generator=added)+len(old.rows)
            counts += torch.bincount(ix,minlength=len(counts))
            loss = base.losses(body,dataset,ix,styles,cameras,model,normal)
            q,t,_ = base.decode(model,dataset.tokens[ix[:,None],styles[:,None],cameras],normal)
            terms = geometry.geometry_terms(refiner.mesh,refiner.mesh.vertices(q,t),reference[ix])
            loss += .25*terms['surface']+.2*terms['height']+.1*terms['seat']+.6*terms['chair']+.8*terms['ground']
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True)
            optimizer.step()
            if step%200==0:
                model.eval()
                row = dict(step=step,loss=loss.item(),standard=fast(refiner,standard,model,normal),
                           devel=fast(refiner,development,model,normal))
                history.append(row)
                geometry.checkpoint(folder,model,normal,step,f'weights_{step}.pt')
                base.write(folder/'history.json',history)
                print(name,row,flush=True)
                model.train()
        # Rank by difficult motion first, with full-body error as an extra penalty.
        rated = [r for r in history if all(r[part]['whole_mm']<=baseline[part]['whole_mm']+1 for part in ('standard','devel'))]
        picked = min(rated or history,key=lambda r:r['devel']['combined_mm']+.25*r['devel']['whole_mm'])
        selected = folder/f'weights_{picked["step"]}.pt'
        (folder/'weights.pt').write_bytes(selected.read_bytes())
        base.write(folder/'training.json',dict(selected_fast=picked,steps=STEPS,sha256=digest(folder/'weights.pt'),
            old_draws=int(counts[:len(old.rows)].sum()),new_draws=int(counts[len(old.rows):].sum()),
            seen_old=int((counts[:len(old.rows)]>0).sum()),seen_new=int((counts[len(old.rows):]>0).sum())))
    base.write(RESULTS/'training_complete.json',dict(seconds=perf_counter()-started,source_sha256=digest(source_weights)))


def summarize(cases):
    summary = evaluation.summarize(cases)
    for stage in ('initial','final'):
        result = summary[stage]
        combined = [r[stage] for r in cases if r['action'].startswith('combined')]
        unilateral = [r[stage] for r in cases if r['action'] in ('left','right')]
        result['combined_mm'] = sum(r['joint_error_mm'] for r in combined)/len(combined)
        result['seat_and_collision'] = sum(r[stage]['collision_free'] and r[stage]['seat_supported'] for r in cases)
        result['single_lift_seat_pass'] = sum(r['collision_free'] and r['seat_supported'] for r in unilateral)
        result['single_lift_outputs'] = len(unilateral)
        result['actions_mm'] = {name:float(np.mean([r[stage]['joint_error_mm'] for r in cases if r['action']==name]))
                                for name in sorted({r['action'] for r in cases})}
    return summary


def gates(before, after, *, combined=False):
    return dict(collision=after['collision_free']>=before['collision_free'],
        seat=after['seat_and_collision']>=before['seat_and_collision']-1,
        whole=after['joint_error_mm']<=before['joint_error_mm']+1.,
        height=after['height_mae_mm']<=before['height_mae_mm']+1.,
        lift=after['lift_accuracy']>=before['lift_accuracy']-.05,
        combined=(after['combined_mm']<=before['combined_mm']-1.) if combined else True)


def evaluate_sets(refiner, datasets, output_file):
    results = {}
    for mode in ('source','control','expanded'):
        refiner.model,refiner.normal = load_model(mode)
        results[mode] = {}
        for name,folder,rows in datasets:
            cases = evaluation.evaluate(refiner,folder,rows)
            summary = summarize(cases)
            results[mode][name] = dict(summary=summary,cases=cases)
            print(mode,name,summary['final'],flush=True)
        base.write(output_file,results)
    return results


def assess():
    assert (RESULTS/'training_complete.json').is_file()
    files = base.read(RESULTS/'development_sha256.json')
    for path,stamp in files.items():
        assert digest(PROJECT/path)==stamp,path
    refiner = Refiner()
    dev_sets = [('standard',base.S,base.rows('val')),('devel',HERE,new_rows('devel'))]
    dev = evaluate_sets(refiner,dev_sets,RESULTS/'development.json')
    report = {}
    for mode in ('control','expanded'):
        report[mode] = {name:gates(dev['source'][name]['summary']['final'],dev[mode][name]['summary']['final'],
                                  combined=name=='devel') for name,_,_ in dev_sets}
    passing = [mode for mode,checks in report.items() if all(all(check.values()) for check in checks.values())]
    choice = min(passing,key=lambda mode:dev[mode]['devel']['summary']['final']['combined_mm']) if passing else 'source'
    decision_path = RESULTS/'decision.json'
    base.write(decision_path,dict(selected=choice,gates=report))
    sealed = digest(decision_path)
    print('frozen development selection',choice,flush=True)
    blind = new_rows('blind')
    old = base.read(PRIOR/'references/examples.json')['examples']
    other = [*old,*base.rows('train'),*base.rows('val'),*base.rows('test'),*new_rows('expanded'),*new_rows('devel')]
    assert {r['family'] for r in blind}.isdisjoint(r['family'] for r in other)
    assert {r['reference_sha256']['pose.npz'] for r in blind}.isdisjoint(r['reference_sha256']['pose.npz'] for r in other)
    blind_files = audit('blind')
    base.write(RESULTS/'blind_sha256.json',base.shared.shared.signature(PROJECT,blind_files))
    data = evaluate_sets(refiner,[('regression',PRIOR,old),('blind',HERE,blind)],RESULTS/'held_out.json')
    checks = gates(data['source']['blind']['summary']['final'],data[choice]['blind']['summary']['final'],combined=True)
    recommended = choice if choice!='source' and all(checks.values()) else 'source'
    assert digest(decision_path)==sealed
    base.write(RESULTS/'outcome.json',dict(selected=choice,recommended=recommended,blind_gates=checks,
        decision_sha256=sealed,development_files=len(files),blind_files=len(blind_files)))
    refiner.model,refiner.normal = load_model(recommended)
    example = HERE/'captures/varied/cases/paired_blind_01_combined_same/views'
    result = refiner.predict(example,HERE/'demo/reconstruction')
    print('recommended',recommended,'example',result['collision_free'],result['seat_supported'],flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('train','assess'))
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    dict(train=train,assess=assess)[args.phase]()
