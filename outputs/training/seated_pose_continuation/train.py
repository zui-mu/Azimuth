"""Matched fine-tuning from the frozen full-body geometry checkpoint."""
from itertools import combinations
from pathlib import Path
import sys
from time import perf_counter

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.with_name('full_body_geometry_study')))
import geometry_study as geo

base = geo.base
RESULTS = HERE/'results'
SEED = 26111722
STEPS = 400
WEIGHTS = {'control': (.10,0.), 'seat': (.70,0.), 'pose': (.10,.35), 'both': (.70,.35)}
ARMS = [16,17,18,19,20,21]
LEGS = [4,5,7,8,10,11]


def validate(body, chair, mesh, data, model, normal):
    result = geo.evaluate(body,chair,mesh,data,model,normal)
    measures = dict(result['aggregate'])
    cases = [case for style in result['styles'].values() for case in style['geometry']['cases']]
    clear = [not case['chair_intersection'] and case['floor_penetration_mm']<=.1 for case in cases]
    supported = [case['minimum_seat_gap_mm'] is not None and -.1<=case['minimum_seat_gap_mm']<=5. for case in cases]
    measures.update(outputs=len(cases),collision_free=sum(clear),seat_supported=sum(supported),
                    valid_seated=sum(a and b for a,b in zip(clear,supported,strict=True)))
    return measures


def eligible(metrics, initial):
    return (all(metrics[key] <= initial[key]+limit for key,limit in (
        ('body22_mm',1.),('upper_mm',3.),('lower_mm',2.),('height_mae_mm',1.)))
        and metrics['lift_binary_accuracy'] >= initial['lift_binary_accuracy']-.05
        and metrics['collision_free'] >= initial['collision_free'])


def rank(metrics):
    return (-metrics['valid_seated'],metrics['body22_mm'],metrics['height_mae_mm'])


def load_decision():
    return base.read(RESULTS/'decision.json')


def load_model(mode):
    if mode == 'source':
        name = base.read(geo.S/'results/decision.json')['selected']
        return geo.load_model(name)
    run = RESULTS/mode
    meta = base.read(run/'training.json')
    path = run/'weights.pt'
    if base.shared.lift.digest(path) != meta['sha256']:
        raise ValueError('Selected checkpoint checksum differs')
    model, normal = load_model('source')
    weights = torch.load(path,map_location='cpu',weights_only=True)
    model.load_state_dict(weights['state'])
    return model.eval(),normal


def train():
    started = perf_counter()
    RESULTS.mkdir(exist_ok=False)
    body, chair, locator = base.runtime()
    mesh = geo.MeshTraining(body,chair)
    training = base.load('train',body,locator,True)
    validation = base.load('val',body,locator,True)
    source, normal = load_model('source')
    with torch.no_grad():
        reference = mesh.vertices(training.q,training.t)
    initial = validate(body,chair,mesh,validation,source,normal)
    base.write(RESULTS/'validation_source.json',initial)
    print('source',initial,flush=True)
    parent = HERE.parents[2]
    digest = base.shared.lift.digest
    source_mode = base.read(geo.S/'results/decision.json')['selected']
    source_weights = geo.S/'results'/source_mode/'weights.pt'
    files = [Path(__file__), HERE/'plan.md', base.ENCODER, base.LOWER_ENCODER,
        source_weights, geo.S/'geometry_study.py', base.S/'full_body.py',parent/'model/chair.json',
        base.S/'references/examples_train.json',base.S/'references/examples_dev.json',
        *training.files,*validation.files]
    base.write(RESULTS/'development_sha256.json',base.shared.shared.signature(parent,files))
    candidates = {}
    triples = torch.tensor(list(combinations(range(6),3)))
    for name,(seat_weight,limb_weight) in WEIGHTS.items():
        folder = RESULTS/name
        folder.mkdir()
        model,_ = load_model('source')
        model.train()
        rng = torch.Generator().manual_seed(SEED)
        optimizer = torch.optim.AdamW(model.parameters(),lr=.00015,weight_decay=.003)
        selected_metrics = initial
        selected_step = 0
        history = []
        geo.checkpoint(folder,model,normal,0,'weights.pt')
        for step in range(1,STEPS+1):
            indices = torch.randint(len(training.rows),(6,),generator=rng)
            styles = (torch.arange(6)%2)[torch.randperm(6,generator=rng)]
            cameras = triples[torch.randint(len(triples),(6,),generator=rng)]
            loss = base.losses(body,training,indices,styles,cameras,model,normal)
            tokens = training.tokens[indices[:,None],styles[:,None],cameras]
            q,t,_ = base.decode(model,tokens,normal)
            surface = mesh.vertices(q,t)
            terms = geo.geometry_terms(mesh,surface,reference[indices])
            loss += (.25*terms['surface']+.2*terms['height']+seat_weight*terms['seat']
                     +.6*terms['chair']+.8*terms['ground'])
            if limb_weight:
                predicted = base.shared.reconstruct_joints(body,q,t)
                target = training.joints[indices]
                limb = sum(F.smooth_l1_loss(predicted[:, group]/.1,target[:, group]/.1,beta=.2)
                           for group in (ARMS,LEGS))/2.
                loss += limb_weight*limb
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True)
            optimizer.step()
            if step%100 == 0:
                model.eval()
                metrics = validate(body,chair,mesh,validation,model,normal)
                accepted = eligible(metrics,initial)
                row = dict(step=step,loss=loss.item(),eligible=accepted,validation=metrics)
                history.append(row)
                print(name,row,flush=True)
                if accepted and rank(metrics) < rank(selected_metrics):
                    selected_step, selected_metrics = step, metrics
                    geo.checkpoint(folder,model,normal,step,'weights.pt')
                geo.checkpoint(folder,model,normal,step,'weights_last.pt')
                base.write(folder/'history.json',history)
                model.train()
        metadata = dict(selected_step=selected_step,validation=selected_metrics,steps=STEPS,seed=SEED,
                        seat_weight=seat_weight,limb_weight=limb_weight,sha256=digest(folder/'weights.pt'),
                        last_sha256=digest(folder/'weights_last.pt'),source_sha256=digest(source_weights))
        base.write(folder/'training.json',metadata)
        candidates[name] = metadata
    selected = min(candidates,key=lambda name:rank(candidates[name]['validation']))
    if candidates[selected]['selected_step'] == 0:
        selected = 'source'
    decision = dict(selected=selected,validation_source=initial,runs=candidates,seconds=perf_counter()-started)
    base.write(RESULTS/'decision.json',decision)
    print('selected by validation:',selected,flush=True)


if __name__ == '__main__':
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    train()
