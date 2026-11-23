"""Compare historical and balanced minibatch sampling under identical training budgets."""
from collections import Counter
from time import perf_counter

import torch
import torch.nn.functional as F

from data import HERE, MODES, capture, digest, feet, historical, tensors, write

RESULTS = HERE / 'results'
SEEDS = (271206, 271207, 271208)
STEPS = 400
PROFILES = ('historical', 'balanced')


def band(target):
    height, side = float(target.max()), int(target.argmax())
    category = next(name for upper, name in zip((8., 14., 20., float('inf')), MODES) if height <= upper)
    return category, side if category != 'ground' else -1


def sampler(new, old, profile):
    historical_bands = Counter(band(x)[0] for x in old.target)
    if profile == 'historical':
        keys = [band(x)[0] for x in new.target]
        weights = historical_bands
    else:
        keys = [(item['asset']['kind'], *band(target)) for item, target in zip(new.items, new.target, strict=True)]
        weights = dict.fromkeys(keys, 1.)
    counts = Counter(keys)
    values = torch.tensor([weights[k] / counts[k] for k in keys], dtype=torch.float64)
    return values / values.sum()


def rank(stats):
    return (stats['height_mae_mm'] + 8. * (1. - stats['near_lift_recall'])
            + 10. * stats['false_lift'] + 3. * (1. - stats['lift_recall']))


@torch.no_grad()
def predictions(model, data):
    logits, heights = model(data.low, data.camera, data.prior)
    return logits, heights, feet.planted_heights(logits, heights)


def measures(model, data):
    logits, _, target = predictions(model, data)
    return historical.metrics(target, data.target, logits.argmax(-1))


def run(model, train, old, val, weights, sampling, seed, folder):
    folder.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(seed + 500)
    full = tensors(train.items + old.items)
    states = feet.state_for_heights(full.target)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0012, weight_decay=.003)
    progress = []
    best = None
    draws = Counter()
    for step in range(1, STEPS + 1):
        take_new = torch.multinomial(sampling, 6, replacement=True, generator=rng)
        take_old = len(train.items) + torch.randint(len(old.items), (2,), generator=rng)
        index = torch.cat((take_new, take_old))
        draws.update(band(train.target[i])[0] for i in take_new.tolist())
        lights = .90 + .20 * torch.rand((8, 1, 1, 1, 1, 1), generator=rng)
        logits, heights = model((full.low[index] * lights).clamp(0., 255.), full.camera[index], full.prior[index])
        loss = (F.cross_entropy(logits, states[index], weight=weights)
                + .8 * F.smooth_l1_loss(heights / 15., full.target[index] / 15., beta=.5))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 4., error_if_nonfinite=True)
        optimizer.step()
        if step % 100 == 0:
            model.eval()
            stats = measures(model, val)
            row = dict(step=step, loss=loss.item(), metrics=stats, score=rank(stats))
            progress.append(row)
            if best is None or row['score'] < best['score']:
                torch.save(dict(state=model.state_dict(), step=step), folder / 'weights.pt')
                best = row
            model.train()
    result = dict(**best, seed=seed, draws=dict(draws), checkpoints=progress,
                  path=(folder / 'weights.pt').relative_to(HERE).as_posix(), sha256=digest(folder / 'weights.pt'))
    write(folder / 'training.json', result)
    print(folder.name, result['step'], result['metrics'], 'new draws', draws, flush=True)
    return result


def load_new(row):
    path = HERE / row['path']
    if digest(path) != row['sha256']:
        raise ValueError('Selected checkpoint has changed')
    network = feet.FootNet()
    network.load_state_dict(torch.load(path, weights_only=True)['state'])
    return network.eval()


def main():
    start = perf_counter()
    runtime = feet.previous.Runtime()
    body, normals = feet.previous.load_model('conditioned')
    train = capture('train', runtime, body, normals)
    val = capture('val', runtime, body, normals)
    _, rows, assets = historical.data_audit('train')
    old = historical.capture('train', runtime, body, normals, rows, assets)
    initial = feet.load_head('low')
    baseline = measures(initial, val)
    states = feet.state_for_heights(old.target)
    weights = ((states.bincount(minlength=3).float() / len(states)).clamp_min(.05) * 3).rsqrt()
    learned = {}
    for profile in PROFILES:
        distribution = sampler(train, old, profile)
        trials = []
        for seed in SEEDS:
            network = feet.FootNet()
            network.load_state_dict(initial.state_dict())
            trials.append(run(network, train, old, val, weights, distribution, seed, RESULTS / profile / f'seed_{seed}'))
        learned[profile] = dict(trials=trials, mean_score=sum(x['score'] for x in trials) / len(trials))
    chosen = min(learned, key=lambda k: learned[k]['mean_score'])
    representative = sorted(learned[chosen]['trials'], key=lambda x: x['score'])[1]
    sealed = {name: digest(HERE / name) for name in (
        'data.py', 'train.py', 'build_pairs.py', 'render_pairs.py', 'captures/train.json', 'captures/val.json')}
    write(RESULTS / 'selection.json', dict(profile=chosen, selected=representative, profiles=learned,
          previous=baseline, receipts=sealed, initial_weight_sha256=digest(feet.RESULTS/'low/weights.pt'),
          samples=dict(new=len(train.items), historical=len(old.items), val=len(val.items)),
          elapsed_seconds=perf_counter() - start))
    print('validation selection:', chosen, 'seed', representative['seed'], flush=True)


if __name__ == '__main__':
    torch.set_num_threads(6)
    torch.set_num_interop_threads(1)
    main()
