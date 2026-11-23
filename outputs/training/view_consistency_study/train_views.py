"""Controlled paired-view consistency ablation with the same images in both arms."""
from hashlib import sha256
from math import log
from time import perf_counter

import torch
import torch.nn.functional as F

from study_data import HERE, PREVIOUS, digest, feet, historical, load_fresh, pairs, previous_head, read, source, tensors, write
from fit_head import pair_loss, score_heights, validation_score

RESULTS = HERE / 'results'
ARMS = ('control', 'consistent')
SEEDS = (282341, 282342, 282343)
STEPS = 400
CONSISTENCY_WEIGHT = .4


def consistency_loss(logits, height):
    first, second = logits[:6].reshape(2, 3, 3).log_softmax(-1)
    midpoint = torch.logaddexp(first, second) - log(2.)
    js = .5 * ((first.exp() * (first-midpoint)).sum(-1) + (second.exp() * (second-midpoint)).sum(-1)).mean()
    a, b = height[:6].reshape(2, 3, 2)
    return js + .5 * F.smooth_l1_loss(a / 10., b / 10., beta=.5)


def grouping(data):
    by_group = {}
    for i, item in enumerate(data.items):
        row = item['record']
        key = row['family'], item['appearance']
        by_group.setdefault(key, {})[item['viewing_group'], row['action']] = i
    actions = ('base', 'reach', 'small_left', 'small_right', 'medium_left', 'medium_right', 'large_left', 'large_right')
    assert all(set(group) == {(view, action) for view in (0,1) for action in actions} for group in by_group.values())
    return torch.tensor([[[group[(view, action)] for action in actions] for view in (0,1)]
                         for group in by_group.values()])


def sample_indices(group, generator):
    context = int(torch.randint(len(group), (1,), generator=generator))
    ground = int(torch.randint(2, (1,), generator=generator))
    band = 2 + 2 * int(torch.randint(3, (1,), generator=generator))
    return group[context][:, [ground, band, band + 1]].flatten()


@torch.no_grad()
def validation(net, data, paired):
    logits, raw = net(data.low, data.camera, data.prior)
    height = feet.planted_heights(logits, raw)
    target = data.target > 8.
    states = height > 8.
    a, b = paired.unbind(1)
    result = score_heights(height, data.target)
    result['both_views_correct'] = float(((states[a] == target[a]) & (states[b] == target[b])).all(1).float().mean())
    result['state_agreement'] = float((states[a] == states[b]).all(1).float().mean())
    result['cross_view_height_mm'] = float((raw[a] - raw[b]).abs().mean())
    return result


def trial(model, arm, seed, data, ntrain, group, val, val_index, weights):
    path = RESULTS / arm / f'seed_{seed}'
    path.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed + 500)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0012, weight_decay=.003)
    target = feet.state_for_heights(data.target)
    batch_sha, history, best = sha256(), [], None
    for step in range(1, STEPS + 1):
        recent = sample_indices(group, generator)
        historic = ntrain + torch.randint(len(target)-ntrain, (2,), generator=generator)
        index = torch.cat((recent, historic))
        batch_sha.update(index.numpy().tobytes())
        brightness = .90 + .20 * torch.rand((8,1,1,1,1,1), generator=generator)
        logits, height = model((data.low[index]*brightness).clamp(0.,255.), data.camera[index], data.prior[index])
        truth = data.target[index]
        loss = (F.cross_entropy(logits, target[index], weight=weights)
                + .8 * F.smooth_l1_loss(height/15., truth/15., beta=.5)
                + .35 * pair_loss(height, truth))
        consistency = consistency_loss(logits, height)
        if arm == 'consistent':
            loss = loss + CONSISTENCY_WEIGHT * consistency
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 4., error_if_nonfinite=True)
        optimizer.step()
        if step % 100 == 0:
            model.eval()
            stats = validation(model, val, val_index)
            score = validation_score(stats) + 5. * (1. - stats['both_views_correct'])
            row = dict(step=step, metrics=stats, score=score, loss=float(loss.detach()),
                       batch_consistency_loss=float(consistency.detach()))
            history.append(row)
            if best is None or score < best['score']:
                best = row
                torch.save(model.state_dict(), path/'weights.pt')
            model.train()
    stamp = dict(**best, seed=seed, history=history, sample_order=batch_sha.hexdigest(),
                 path=(path/'weights.pt').relative_to(HERE).as_posix(), sha256=digest(path/'weights.pt'))
    write(path/'training.json', stamp)
    print(arm, seed, best, flush=True)
    return stamp


def load_checkpoint(record):
    path = HERE / record['path']
    assert digest(path) == record['sha256']
    result = feet.FootNet()
    result.load_state_dict(torch.load(path, weights_only=True))
    return result.eval()


def fit():
    started = perf_counter()
    runtime = feet.previous.Runtime()
    body, normal = feet.previous.load_model('conditioned')
    train, _ = source.load_split('train', runtime, body, normal)
    val, audit = load_fresh('view_val', runtime, body, normal)
    _, rows, assets = historical.data_audit('train')
    old = historical.capture('train', runtime, body, normal, rows, assets)
    full = tensors(train.items + old.items)
    groups = grouping(train)
    good = torch.tensor(pairs(val.items))
    old_states = feet.state_for_heights(old.target)
    weights = ((old_states.bincount(minlength=3).float()/len(old_states)).clamp_min(.05)*3).rsqrt()
    initial = previous_head()
    print('captured',len(train.items),len(old.items),len(val.items),'validation pairs',len(good),flush=True)
    variants = {}
    for arm in ARMS:
        scores = []
        for seed in SEEDS:
            model = feet.FootNet()
            model.load_state_dict(initial.state_dict())
            scores.append(trial(model, arm, seed, full, len(train.items), groups, val, good, weights))
        variants[arm] = dict(trials=scores, representative=sorted(scores,key=lambda x:x['score'])[1],
                             mean_score=sum(r['score'] for r in scores)/len(scores))
    assert all(a['sample_order']==b['sample_order'] for a,b in
               zip(*(variants[arm]['trials'] for arm in ARMS), strict=True))
    chosen = min(variants,key=lambda arm:variants[arm]['mean_score'])
    lock = {name:digest(HERE/name) for name in ('train_views.py','study_data.py','evaluate_views.py',
            'build_fresh.py','render_fresh.py','captures/view_val.json')}
    write(RESULTS/'selection.json',dict(selected=chosen, variants=variants, sealed=lock, validation_audit=audit,
          previous=validation(initial,val,good), previous_selection_sha256=digest(PREVIOUS/'results/selection.json'),
          train_capture_sha256=digest(PREVIOUS/'captures/train.json'), elapsed_seconds=perf_counter()-started))
    print('selected on validation only',chosen,flush=True)


if __name__ == '__main__':
    torch.set_num_threads(6)
    torch.set_num_interop_threads(1)
    fit()
