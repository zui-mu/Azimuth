"""Select one practical candidate on validation after the normal geometry solver."""
from pathlib import Path
import json

import torch

from assess_run import Refiner, compare, summarize, train, base, assess
from refine import foot_heights

HERE = Path(__file__).resolve().parent


def prepare(refiner):
    items = []
    with torch.no_grad():
        for style in base.STYLES:
            for row in base.rows('val'):
                case_id = row['id']
                folder = base.S/'captures'/style/'cases'/case_id/'views'
                records = sorted(base.read(folder/'cameras.json'),key=lambda r:r['id'])
                tokens = refiner.tokens(folder,records)
                q,t = base.shared.load_pose(base.S/'references/cases'/case_id/'reference/pose.npz')
                _,joints = refiner.body(torch.tensor(q),torch.tensor(t),mesh=False)
                pixels,depth = assess.project(joints,records)
                in_frame = (depth>0)&((pixels>=0)&(pixels<=1)).all(-1)
                height = torch.tensor([row['height_mm'][side] for side in ('left','right')])
                image_size = torch.tensor([[r['width'],r['height']] for r in records])[:,None,:]
                items.append((tokens,joints,height,pixels,in_frame,image_size,records))
    return items


def evaluate(refiner, model, normal, items):
    cases = []
    with torch.no_grad():
        poses, translations, _ = base.decode(model,torch.stack([row[0] for row in items]),normal)
    for q,t,item in zip(poses,translations,items,strict=True):
        tokens, *targets = item
        refined_q, refined_t, checks = refiner.refine(q,t,tokens)
        with torch.no_grad():
            _,old = refiner.body(q,t,mesh=False)
            _,new = refiner.body(refined_q,refined_t,mesh=False)
        cases.append(dict(method=checks['method'],joint_drift_mm=checks['joint_drift_mm'],
                          image_landmark_change_px=checks['image_error_px_after']-checks['image_error_px_before'],
                          initial=assess.metrics(old,checks['initial'],*targets),
                          final=assess.metrics(new,checks['final'],*targets)))
    return summarize(cases)


def run():
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    run_decision = train.load_decision()
    digest = base.shared.lift.digest
    refiner = Refiner()
    data = prepare(refiner)
    source,normal = train.load_model('source')
    start = source.state_dict()
    scores = {'source':evaluate(refiner,source,normal,data)}
    baseline = scores['source']['final']
    print('source',baseline,flush=True)
    eligible = []
    model = base.FullBodyNet(2384).eval()
    for name in train.WEIGHTS:
        path = train.RESULTS/name/'weights_last.pt'
        assert digest(path)==run_decision['runs'][name]['last_sha256']
        end = torch.load(path,map_location='cpu',weights_only=True)['state']
        for ratio in (.5,1.):
            label = f'{name}_{int(ratio*100)}'
            model.load_state_dict({key:start[key].lerp(end[key],ratio) for key in start})
            result = evaluate(refiner,model,normal,data)
            gates = compare(baseline,result['final'])
            result['gates'] = gates
            scores[label] = result
            print(label,result['final'],gates,flush=True)
            if all(gates.values()):
                eligible.append((label,name,ratio))
    selected = 'source'
    metadata = {}
    if eligible:
        selected,name,ratio = min(eligible,key=lambda e:(-scores[e[0]]['final']['valid_seated'],
            scores[e[0]]['final']['joint_error_mm'],scores[e[0]]['final']['height_mae_mm']))
        end = torch.load(train.RESULTS/name/'weights_last.pt',map_location='cpu',weights_only=True)['state']
        model.load_state_dict({key:start[key].lerp(end[key],ratio) for key in start})
        target = train.RESULTS/'refined_candidate'
        target.mkdir(exist_ok=False)
        train.geo.checkpoint(target,model,normal,400,'weights.pt')
        metadata = dict(sha256=digest(target/'weights.pt'),selected_step=400,mixture=ratio,training_group=name)
        base.write(target/'training.json',metadata)
    base.write(train.RESULTS/'refined_validation.json',dict(selected=selected,metadata=metadata,scores=scores,
        rules_sha256=digest(HERE/'refined_validation_rules.md')))
    print('validated end-to-end:',selected,flush=True)


if __name__=='__main__':
    run()
