"""Train matched native and downsampled foot-crop classifiers and regressors."""
import argparse
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from foot_model import HERE, PRIOR, PROJECT, RESULTS, SEED, FootNet, base, geometry, inputs, load_head
from foot_model import local_cameras, planted_heights, previous, read, state_for_heights, write

HASH = previous.preceding.digest
SIZE = {'train':(80,6),'val':(20,3),'test':(30,3),'fresh':(30,3)}
STEPS = 400
STYLES = ('plain','varied')
TRAIN_TRIPLES = ((0,2,4),(1,3,5))


def manifest(split):
    return (HERE if split=='fresh' else PRIOR)/'references'/f'{split}.json'


def data_audit(split):
    file = manifest(split)
    rows = sorted(read(file)['examples'],key=lambda row:row['id'])
    root = HERE if split=='fresh' else PRIOR
    report_path = HERE/'captures'/f'{split}.json'
    report = read(report_path)
    count,view_count = SIZE[split]
    assert len(rows)==count and len({r['id'] for r in rows})==count
    assert report['manifest']==HASH(file) and len(report['images'])==count*2*view_count and report['projection_max_px']<.01
    audit = {file,report_path}
    expected = set()
    ids = {row['furniture'] for row in rows}
    assets = {name:geometry(root/'furniture'/name) for name in ids}
    for name,asset in assets.items():
        assert asset['split']==split
        audit.update((root/'furniture'/name/'furniture.json',root/'furniture'/name/asset['mesh']))
    for row in rows:
        quality = root/'references/cases'/row['id']/'reference'
        for name,value in row['reference_sha256'].items():
            p = quality/name
            assert HASH(p)==value,p
            audit.add(p)
        for style in STYLES:
            views = HERE/'captures'/style/'cases'/row['id']/'views'
            cameras = read(views/'cameras.json')
            assert cameras==report['rigs'][row['furniture']] and len(cameras)==view_count
            assert read(views/'registration.json')['furniture']==row['furniture']
            audit.update((views/'cameras.json',views/'registration.json'))
            expected.update((views/r['image']).relative_to(HERE).as_posix() for r in cameras)
    assert expected==report['images'].keys()
    for image,value in report['images'].items():
        path = HERE/image
        assert HASH(path)==value,path
        with Image.open(path) as picture:
            assert picture.size==(512,384)
            picture.verify()
        audit.add(path)
    return sorted(audit),rows,assets


@torch.no_grad()
def capture(split,runtime,body,normal,rows,assets):
    data = []
    for row in rows:
        asset = assets[row['furniture']]
        for look in STYLES:
            folder = HERE/'captures'/look/'cases'/row['id']/'views'
            reg = read(folder/'registration.json')
            cameras = sorted(read(folder/'cameras.json'),key=lambda r:r['id'])
            records = local_cameras(cameras,reg['world_from_furniture'])
            evidence = runtime.tokens(folder,records,asset)
            for triple in TRAIN_TRIPLES if split=='train' else ((0,1,2),):
                sample = inputs(runtime,body,normal,folder,[records[i] for i in triple],asset,evidence[list(triple)])
                sample.update(target=torch.tensor([row['height_mm'][side] for side in ('left','right')]),
                              record=row,appearance=look,asset=asset,folder=folder)
                data.append(sample)
    tensors = {key:torch.stack([sample[key] for sample in data]) for key in
               ('target','camera','prior','high','low','original')}
    return SimpleNamespace(items=data,**tensors)


def metrics(estimate,truth,state=None):
    target = truth>8.
    if state is None:
        predicted = estimate>8.
    else:
        predicted = state[:,None] == torch.tensor([1,2])
    near = target & (truth<=20.)
    both_off = ~target
    return dict(feet=int(target.numel()),positives=int(target.sum()),height_mae_mm=float((estimate-truth).abs().mean()),
        lift_accuracy=float((target==predicted).float().mean()),
        lift_recall=float((target&predicted).sum()/target.sum().clamp_min(1)),
        false_lift=float((both_off&predicted).sum()/both_off.sum().clamp_min(1)),
        near_lift_recall=float((near&predicted).sum()/near.sum().clamp_min(1)),near_lift_count=int(near.sum()),
        whole_state_accuracy=float((predicted==target).all(dim=-1).float().mean()))


@torch.no_grad()
def infer_network(model,data,mode,blank=False):
    images = getattr(data,mode)
    if blank:
        images = torch.full_like(images,127)
    logits,heights = model(images,data.camera,data.prior)
    return logits,planted_heights(logits,heights)


def rank(row):
    return row['height_mae_mm']+8.*(1-row['lift_recall'])+5.*row['false_lift']


def train():
    time = perf_counter()
    RESULTS.mkdir(exist_ok=False)
    runtime = previous.Runtime()
    body,normal = previous.load_model('conditioned')
    train_files, rows, assets = data_audit('train')
    train = capture('train',runtime,body,normal,rows,assets)
    val_files, rows, assets = data_audit('val')
    validation = capture('val',runtime,body,normal,rows,assets)
    assert {r['asset']['id'] for r in train.items}.isdisjoint(r['asset']['id'] for r in validation.items)
    frozen = [*train_files,*val_files,HERE/'plan.md',HERE/'foot_model.py',Path(__file__),
        PRIOR/'results/conditioned/training.json',PRIOR/'results/conditioned/weights_600.pt',
        PRIOR/'predict.py',PRIOR/'support_solver.py',base.ENCODER,base.LOWER_ENCODER]
    write(RESULTS/'development_sha256.json',base.shared.shared.signature(PROJECT,frozen))
    baseline = metrics(validation.original,validation.target)
    print('validation old heights',baseline,flush=True)
    states = state_for_heights(train.target)
    weights = ((states.bincount(minlength=3).float()/len(states)).clamp_min(.05)*3).rsqrt()
    scores = {}
    for mode in ('low','high'):
        folder = RESULTS/mode
        folder.mkdir()
        torch.manual_seed(SEED)
        rng = torch.Generator().manual_seed(SEED+1)
        model = FootNet()
        optimizer = torch.optim.AdamW(model.parameters(),lr=.0012,weight_decay=.003)
        history = []
        best = None
        for step in range(1,STEPS+1):
            index = torch.randint(len(states),(8,),generator=rng)
            pictures = getattr(train,mode)[index]
            lights = .90+.20*torch.rand((len(index),1,1,1,1,1),generator=rng)
            logits,heights = model((pictures*lights).clamp(0.,255.),train.camera[index],train.prior[index])
            loss = F.cross_entropy(logits,states[index],weight=weights) + .8*F.smooth_l1_loss(heights/15.,train.target[index]/15.,beta=.5)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),4.,error_if_nonfinite=True)
            optimizer.step()
            if step%100==0:
                model.eval()
                prediction,height = infer_network(model,validation,mode)
                measure = metrics(height,validation.target,prediction.argmax(-1))
                row = dict(step=step,loss=loss.item(),metrics=measure,score=rank(measure))
                history.append(row)
                if best is None or row['score']<best['score']:
                    torch.save(dict(state=model.state_dict(),step=step),folder/'weights.pt')
                    best = row
                write(folder/'history.json',history)
                print(mode,row,flush=True)
                model.train()
        scores[mode] = best
        write(folder/'training.json',dict(steps=STEPS,sha256=HASH(folder/'weights.pt'),selected=best,seed=SEED))
    picked = min(scores,key=lambda mode:scores[mode]['score'])
    write(RESULTS/'head_selection.json',dict(selected=picked,baseline=baseline,validation=scores,
        samples=len(train.items),seconds=perf_counter()-time))
    print('selected using only validation',picked,flush=True)


if __name__=='__main__':
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    train()
