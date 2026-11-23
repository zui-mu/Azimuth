"""Train and assess geometry-aware full-body pose regression on registered furniture."""
import argparse
from collections import Counter
from itertools import combinations
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from predict import HERE, PROJECT, RESULTS, Runtime, base, chair, clear, decode, foot_heights, geometry, load_geometry
from predict import local_cameras, new_model, load_model, preceding, read, seat_gap, write

SEED = 261119404
STEPS = 600
CHAIR_DATA = preceding.HERE
OLD_REGRESSION = HERE.with_name('seated_pose_continuation')
SIZE = {'train':(80,6),'val':(20,3),'test':(30,3)}
digest = preceding.digest


def view_files(root,row):
    return [root/'captures'/style/'cases'/row['id']/'views' for style in base.STYLES]


def rows(root,name):
    return sorted(read(root/'references'/f'{name}.json')['examples'],key=lambda row:row['id'])


def audit(split):
    source = HERE/'captures'/f'{split}_full.json'
    report = read(source)
    manifest = HERE/'references'/f'{split}.json'
    items = rows(HERE,split)
    count,views = SIZE[split]
    assert len(items)==count and len(report['images'])==count*views*2
    assert report['manifest_sha256']==digest(manifest) and report['projection_max_px']<.01
    ids = {row['furniture'] for row in items}
    assert set(report['rigs'])==ids
    files = [source,manifest]
    for name in ids:
        folder = HERE/'furniture'/name
        asset = load_geometry(folder)
        assert asset['split']==split and len(report['rigs'][name])==views
        files.extend((folder/'furniture.json',folder/asset['mesh']))
    expected_images = set()
    for row in items:
        assert row['split']==split
        ref = HERE/'references/cases'/row['id']/'reference'
        for filename,stamp in row['reference_sha256'].items():
            file = ref/filename
            assert digest(file)==stamp,file
            files.append(file)
        check = read(ref/'quality.json')['geometry']
        assert clear(check) and -.1<=seat_gap(check)<=5.
        for folder in view_files(HERE,row):
            camera = folder/'cameras.json'
            registration = folder/'registration.json'
            assert read(camera)==report['rigs'][row['furniture']]
            assert read(registration)['furniture']==row['furniture']
            expected_images.update((folder/r['image']).relative_to(HERE).as_posix() for r in read(camera))
            files.extend((camera,registration))
    assert expected_images==set(report['images'])
    for name,stamp in report['images'].items():
        path = HERE/name
        assert digest(path)==stamp,path
        with Image.open(path) as picture:
            assert picture.size==(256,192)
            picture.verify()
        files.append(path)
    return files, ids


@torch.no_grad()
def capture(runtime,root,items,assets):
    poses, positions, cameras, tokens, contacts, kinds, ids = [],[],[],[],[],[],[]
    files = []
    for row in items:
        name = row.get('furniture','chair_original')
        asset = assets[name]
        ref = root/'references/cases'/row['id']/'reference'
        q,t = base.shared.load_pose(ref/'pose.npz')
        poses.append(q)
        positions.append(t)
        files.append(ref/'pose.npz')
        quality = read(ref/'quality.json')['geometry']
        assigned = row.get('seat_sides') or [s for s,gap in quality['seat_gap_mm'].items() if gap is not None and -.1<=gap<=5.]
        targets = [s in assigned for s in ('left','right')]+[row['height_mm'][s]<=5. for s in ('left','right')]
        contacts.append(targets)
        kinds.append(asset['kind'])
        ids.append(name)
        case_tokens=[]
        first_camera = None
        for folder in view_files(root,row):
            records = sorted(read(folder/'cameras.json'),key=lambda camera:camera['id'])
            files.extend([folder/'cameras.json',*(folder/r['image'] for r in records)])
            if name!='chair_original':
                data = read(folder/'registration.json')
                assert data['furniture']==name
                records = local_cameras(records,data['world_from_furniture'])
            matrix = torch.stack([base.shared.lift.camera_vector(r) for r in records])
            if first_camera is not None:
                torch.testing.assert_close(matrix,first_camera,rtol=0.,atol=0.)
            else:
                first_camera = matrix
            case_tokens.append(runtime.tokens(folder,records,asset))
        cameras.append(first_camera)
        tokens.append(torch.stack(case_tokens))
    q = torch.tensor(np.asarray(poses),dtype=torch.float32)
    t = torch.tensor(np.asarray(positions),dtype=torch.float32)
    joints = base.shared.reconstruct_joints(runtime.body,q,t)
    return SimpleNamespace(rows=items,q=q,t=t,joints=joints,tokens=torch.stack(tokens),cameras=torch.stack(cameras),
        contacts=torch.tensor(contacts,dtype=torch.float32),kinds=kinds,ids=ids,files=files)


def merge(*datasets):
    return SimpleNamespace(**{name:torch.cat([getattr(d,name) for d in datasets]) for name in ('q','t','joints','tokens','cameras','contacts')},
        **{name:[value for d in datasets for value in getattr(d,name)] for name in ('rows','kinds','ids','files')})


def asset_table():
    return {'chair_original':chair(),**{p.name:load_geometry(p) for p in (HERE/'furniture').iterdir() if p.is_dir()}}


@torch.no_grad()
def quick(runtime,model,normal,data):
    predictions=[]
    for style in range(2):
        q,t,_ = decode(model,data.tokens[:,style],normal)
        j = base.shared.reconstruct_joints(runtime.body,q,t)
        predictions.append((j[:,:22]-data.joints[:,:22]).norm(dim=-1).mean(-1)*1000.)
    error = torch.stack(predictions).mean(0)
    return {kind:float(error[torch.tensor([k==kind for k in data.kinds])].mean()) for kind in sorted(set(data.kinds))}


def run_train():
    started = perf_counter()
    RESULTS.mkdir(exist_ok=False)
    train_files, train_assets = audit('train')
    val_files, val_assets = audit('val')
    assert train_assets.isdisjoint(val_assets)
    runtime = Runtime()
    assets = asset_table()
    old = merge(capture(runtime,base.S,base.rows('train'),assets),
        capture(runtime,CHAIR_DATA,preceding.new_rows('expanded'),assets))
    added = capture(runtime,HERE,rows(HERE,'train'),assets)
    data = merge(old,added)
    validation = capture(runtime,HERE,rows(HERE,'val'),assets)
    prior_validation = capture(runtime,base.S,base.rows('val'),assets)
    models = {name:runtime.constraints(asset) for name,asset in assets.items() if name in set(data.ids)}
    mesh = models['chair_original']
    assert all(torch.equal(model.vertex_indices,mesh.vertex_indices) for model in models.values())
    with torch.no_grad():
        references = mesh.vertices(data.q,data.t)
    files = [*train_files,*val_files,*data.files,*validation.files,*prior_validation.files,Path(__file__),
        HERE/'predict.py',HERE/'support_solver.py',HERE/'furniture.py',HERE/'plan.md',base.ENCODER,base.LOWER_ENCODER,
        CHAIR_DATA/'results/expanded/weights.pt',CHAIR_DATA/'results/expanded/training.json']
    write(RESULTS/'development_sha256.json',base.shared.shared.signature(PROJECT,files))
    start,normal = new_model('source')
    baseline = dict(**quick(runtime,start,normal,validation),**quick(runtime,start,normal,prior_validation))
    write(RESULTS/'baseline.json',baseline)
    print('source validation',baseline,flush=True)
    triples = torch.tensor(list(combinations(range(6),3)))
    asset_index = {name:torch.tensor([i for i,n in enumerate(data.ids) if n==name]) for name in models}
    lookup = torch.empty(len(data.rows),dtype=torch.long)
    for number,positions in enumerate(asset_index.values()):
        lookup[positions] = number
    for mode in ('mixed','conditioned'):
        folder = RESULTS/mode
        folder.mkdir()
        torch.manual_seed(SEED)
        model,_ = new_model(mode)
        rng = torch.Generator().manual_seed(SEED+1)
        optimizer = torch.optim.AdamW(model.parameters(),lr=.00017,weight_decay=.003)
        history = []
        for step in range(1,STEPS+1):
            idx = torch.cat((torch.randint(len(old.rows),(4,),generator=rng),
                             len(old.rows)+torch.randint(len(added.rows),(4,),generator=rng)))
            styles = (torch.arange(8)%2)[torch.randperm(8,generator=rng)]
            cameras = triples[torch.randint(len(triples),(8,),generator=rng)]
            loss = base.losses(runtime.body,data,idx,styles,cameras,model,normal)
            tokens = data.tokens[idx[:,None],styles[:,None],cameras]
            q,t,contacts = decode(model,tokens,normal)
            verts = mesh.vertices(q,t)
            for tag,current in enumerate(models.values()):
                chosen = lookup[idx]==tag
                if chosen.any():
                    terms = geometry.geometry_terms(current,verts[chosen],references[idx[chosen]])
                    loss = loss + chosen.float().mean()*(.25*terms['surface']+.2*terms['height']+.1*terms['seat']
                            +.6*terms['chair']+.8*terms['ground'])
            if contacts is not None:
                loss = loss + .12*F.binary_cross_entropy_with_logits(contacts,data.contacts[idx])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True)
            optimizer.step()
            if step%200==0:
                checks = dict(**quick(runtime,model,normal,validation),**quick(runtime,model,normal,prior_validation))
                row = dict(step=step,loss=loss.item(),validation=checks)
                history.append(row)
                torch.save(dict(state=model.state_dict(),step=step),folder/f'weights_{step}.pt')
                write(folder/'history.json',history)
                print(mode,row,flush=True)
        rated = [r for r in history if r['validation']['chair']<=baseline['chair']+2.]
        picked = min(rated or history,key=lambda r:(r['validation']['bench']+r['validation']['bed'])/2.)
        weights = f'weights_{picked["step"]}.pt'
        write(folder/'training.json',dict(weights=weights,sha256=digest(folder/weights),selected=picked,
            steps=STEPS,new_draws=STEPS*4,chair_draws=STEPS*4))
    write(RESULTS/'training_complete.json',dict(seconds=perf_counter()-started,train_poses=len(data.rows),
        new_poses=len(added.rows),validation_instances=sorted(val_assets)))


def measures(runtime,q,t,asset,record,joints,check,cameras):
    _,pose = runtime.body(q,t,mesh=False)
    error = (pose[:22]-joints[:22]).norm(dim=-1).mean().item()*1000.
    actual,_ = base.shared.project_joints(pose[None,:22],cameras[None])
    expected,depth = base.shared.project_joints(joints[None,:22],cameras[None])
    valid = ((expected>=0)&(expected<=1)).all(-1)&(depth>0)
    px = ((actual-expected)*torch.tensor([256.,192.])).norm(dim=-1)[valid].mean().item()
    feet = foot_heights(check)
    target = torch.tensor([record['height_mm'][s] for s in ('left','right')])
    gap = seat_gap(check)
    return dict(body_mm=error,projection_px=px,foot_mm=(feet-target).abs().mean().item(),
        lift_correct=int(((feet>8.)==(target>8.)).sum()),collision_free=clear(check),
        seat=gap is not None and -.1<=gap<=5.,seat_gap_mm=gap)


def evaluate(runtime,mode,data,assets):
    model,normal = load_model(mode)
    results=[]
    for style,look in enumerate(base.STYLES):
        features_batch = data.tokens[:,style]
        with torch.no_grad():
            q,t,logits = decode(model,features_batch,normal)
        for i,row in enumerate(data.rows):
            asset = assets[data.ids[i]]
            p,translation,checks = runtime.refine(q[i],t[i],features_batch[i],asset,logits[i] if logits is not None else None)
            common = (row,data.joints[i])
            cameras = data.cameras[i]
            before = measures(runtime,q[i],t[i],asset,*common,checks['initial'],cameras)
            after = measures(runtime,p,translation,asset,*common,checks['final'],cameras)
            results.append(dict(id=row['id'],kind=asset['kind'],style=look,action=row['action'],method=checks['method'],
                before=before,after=after))
    summaries = {}
    for label in ('all',*sorted(set(data.kinds))):
        entries = [r for r in results if label=='all' or r['kind']==label]
        summaries[label] = {}
        for stage in ('before','after'):
            values = [r[stage] for r in entries]
            summaries[label][stage] = dict(cases=len(values),
                body_mm=float(np.mean([v['body_mm'] for v in values])),
                projection_px=float(np.mean([v['projection_px'] for v in values])),
                foot_mm=float(np.mean([v['foot_mm'] for v in values])),
                lift_accuracy=sum(v['lift_correct'] for v in values)/(2*len(values)),
                collision_free=sum(v['collision_free'] for v in values),
                seated=sum(v['seat'] and v['collision_free'] for v in values),
                methods=dict(Counter(r['method'] for r in entries)))
    print(mode,{k:v['after'] for k,v in summaries.items()},flush=True)
    return dict(summary=summaries,cases=results)


def meeting(source,result,chair_source,chair_result):
    a = source['summary']['all']['after']
    b = result['summary']['all']['after']
    old = chair_source['summary']['all']['after']
    updated = chair_result['summary']['all']['after']
    return dict(pose=b['body_mm']<=a['body_mm']-1.,collision=b['collision_free']==b['cases'],
                seated=b['seated']>=a['seated'],chair=updated['body_mm']<=old['body_mm']+2.)


def run_assess():
    assert (RESULTS/'training_complete.json').is_file()
    sealed = read(RESULTS/'development_sha256.json')
    for name,stamp in sealed.items():
        assert digest(PROJECT/name)==stamp,name
    runtime = Runtime()
    assets = asset_table()
    val = capture(runtime,HERE,rows(HERE,'val'),assets)
    chair_val = capture(runtime,base.S,base.rows('val'),assets)
    modes = ('source','mixed','conditioned')
    dev = {mode:dict(furniture=evaluate(runtime,mode,val,assets),chair=evaluate(runtime,mode,chair_val,assets)) for mode in modes}
    write(RESULTS/'validation.json',dev)
    val_gates = {mode:meeting(dev['source']['furniture'],dev[mode]['furniture'],dev['source']['chair'],dev[mode]['chair']) for mode in modes[1:]}
    passing = [m for m,x in val_gates.items() if all(x.values())]
    selected = min(passing,key=lambda m:dev[m]['furniture']['summary']['all']['after']['body_mm']) if passing else 'source'
    write(RESULTS/'validation_selection.json',dict(selected=selected,gates=val_gates))
    print('validation selected',selected,flush=True)
    files,test_ids = audit('test')
    used_ids = {r['furniture'] for s in ('train','val') for r in rows(HERE,s)}
    assert used_ids.isdisjoint(test_ids)
    registries = [read(HERE/'captures'/f'{s}_full.json')['rigs'] for s in ('train','val','test')]
    rigs = [{str((r['K'],r['R'],r['t'])) for group in registry.values() for r in group} for registry in registries]
    assert all(not (rigs[i]&rigs[j]) for i,j in combinations(range(3),2))
    write(RESULTS/'acceptance_sha256.json',base.shared.shared.signature(PROJECT,files))
    test = capture(runtime,HERE,rows(HERE,'test'),assets)
    regression = capture(runtime,OLD_REGRESSION,rows(OLD_REGRESSION,'examples'),assets)
    results = {mode:dict(furniture=evaluate(runtime,mode,test,assets),chair=evaluate(runtime,mode,regression,assets)) for mode in modes}
    gates = meeting(results['source']['furniture'],results[selected]['furniture'],results['source']['chair'],results[selected]['chair'])
    recommended = selected if all(gates.values()) else 'source'
    write(RESULTS/'evaluation.json',results)
    write(RESULTS/'decision.json',dict(validation_selected=selected,recommended=recommended,gates=gates,
        development_records=len(sealed),acceptance_records=len(files),unseen_furniture=sorted(test_ids)))
    print('recommendation',recommended,gates,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('train','assess'))
    args=parser.parse_args()
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    dict(train=run_train,assess=run_assess)[args.phase]()
