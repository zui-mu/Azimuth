"""Compare matched-data sampling, extra ground examples, and paired height supervision."""
from collections import Counter
from time import perf_counter

import torch
import torch.nn.functional as F

from dataset import HERE, digest, feet, historical, load_split, read, tensors, write

RESULTS = HERE / 'results'
SEEDS = (281091, 281092, 281093)
GROUPS = ('balanced', 'ground_sampling', 'paired_height')
STEPS = 400
PAIR_WEIGHT = .35


@torch.no_grad()
def measure(model, data):
    logits, raw = model(data.low, data.camera, data.prior)
    return score_heights(feet.planted_heights(logits, raw), data.target)


def score_heights(estimate, truth):
    stats = historical.metrics(estimate, truth)
    prediction = estimate > 8.
    low = (truth > 8.) & (truth <= 14.)
    high = truth > 20.
    stats['low_recall_lr'] = ((prediction & low).sum(0) / low.sum(0).clamp_min(1)).tolist()
    stats['low_count_lr'] = low.sum(0).tolist()
    stats['large_recall'] = float((high & prediction).sum() / high.sum().clamp_min(1))
    return stats


def validation_score(stats):
    shortfall = max(0., .8 - stats['near_lift_recall']) + max(0., .7 - min(stats['low_recall_lr']))
    shortfall += max(0., stats['false_lift'] - .05) + max(0., .95 - stats['large_recall'])
    return (stats['height_mae_mm'] + 40. * shortfall + 8. * stats['false_lift']
            + 10. * (1. - stats['whole_state_accuracy']))


def sampler(data):
    strata = [(x['asset']['kind'], x['record']['band'], x['record']['lifted_side']) for x in data.items]
    counts = Counter(strata)
    weights = torch.tensor([1. / counts[key] for key in strata])
    groups = {}
    for index, item in enumerate(data.items):
        row = item['record']
        groups.setdefault((row['family'], item['appearance'], item['viewing_group']), {})[row['action']] = index
    variants = ('base', 'reach', 'small_left', 'small_right', 'medium_left', 'medium_right', 'large_left', 'large_right')
    assert all(set(actions) == set(variants) for actions in groups.values())
    entries = torch.tensor([[actions[action] for action in variants] for actions in groups.values()])
    return weights, entries


def sample_new(profile, weights, family, rng):
    if profile == 'balanced':
        return torch.multinomial(weights, 6, replacement=True, generator=rng)
    context = torch.randint(len(family), (2,), generator=rng)
    ground = torch.randint(2, (2,), generator=rng)
    band = 2 + 2 * torch.randint(3, (2,), generator=rng)
    return family[context[:, None], torch.stack((ground, band, band + 1), dim=1)].flatten()


def pair_loss(predicted, target):
    paired_predictions = predicted[:6].reshape(2, 3, 2)
    paired_targets = target[:6].reshape(2, 3, 2)
    d_pred = paired_predictions[:, 1:] - paired_predictions[:, :1]
    d_true = paired_targets[:, 1:] - paired_targets[:, :1]
    return F.smooth_l1_loss(d_pred / 10., d_true / 10., beta=.5)


def train_trial(profile, model, full, train_count, val, weights, family, class_weights, seed):
    folder = RESULTS / profile / f'seed_{seed}'
    folder.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(seed + 500)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0012, weight_decay=.003)
    states = feet.state_for_heights(full.target)
    history, draws = [], Counter()
    best = None
    import hashlib
    sequence = hashlib.sha256()
    for step in range(1, STEPS + 1):
        current = sample_new(profile, weights, family, rng)
        old = train_count + torch.randint(len(states) - train_count, (2,), generator=rng)
        index = torch.cat((current, old))
        sequence.update(index.numpy().tobytes())
        draws.update(f'{full.items[i]["record"]["band"]}:{full.items[i]["record"]["lifted_side"]}'
                     for i in current.tolist())
        light = .90 + .20 * torch.rand((len(index), 1, 1, 1, 1, 1), generator=rng)
        logits, height = model((full.low[index] * light).clamp(0., 255.), full.camera[index], full.prior[index])
        target = full.target[index]
        loss = (F.cross_entropy(logits, states[index], weight=class_weights)
                + .8 * F.smooth_l1_loss(height / 15., target / 15., beta=.5))
        if profile == 'paired_height':
            loss = loss + PAIR_WEIGHT * pair_loss(height, target)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 4., error_if_nonfinite=True)
        optimizer.step()
        if step % 100 == 0:
            model.eval()
            stats = measure(model, val)
            row = dict(step=step, metrics=stats, score=validation_score(stats), loss=float(loss.detach()))
            if best is None or row['score'] < best['score']:
                best = row
                torch.save(model.state_dict(), folder / 'weights.pt')
            history.append(row)
            model.train()
    record = dict(**best, seed=seed, draws=dict(draws), batch_sequence=sequence.hexdigest(), checkpoints=history,
                  path=(folder/'weights.pt').relative_to(HERE).as_posix(), sha256=digest(folder/'weights.pt'))
    write(folder / 'training.json', record)
    print(profile, seed, 'validation', best, 'new draws', draws, flush=True)
    return record


def load_checkpoint(entry):
    path = HERE / entry['path']
    assert digest(path) == entry['sha256']
    model = feet.FootNet()
    model.load_state_dict(torch.load(path, weights_only=True))
    return model.eval()


def fit():
    clock = perf_counter()
    runtime = feet.previous.Runtime()
    body, normal = feet.previous.load_model('conditioned')
    train, train_audit = load_split('train', runtime, body, normal)
    val, val_audit = load_split('val', runtime, body, normal)
    _, rows, assets = historical.data_audit('train')
    old = historical.capture('train', runtime, body, normal, rows, assets)
    print('feature batches ready', len(train.items), len(val.items), len(old.items), flush=True)
    weights, family = sampler(train)
    full = tensors(train.items + old.items)
    old_states = feet.state_for_heights(old.target)
    class_weights = ((old_states.bincount(minlength=3).float() / len(old_states)).clamp_min(.05) * 3).rsqrt()
    initial = feet.load_head('low')
    profiles = {}
    for profile in GROUPS:
        records = []
        for seed in SEEDS:
            model = feet.FootNet()
            model.load_state_dict(initial.state_dict())
            records.append(train_trial(profile, model, full, len(train.items), val, weights, family, class_weights, seed))
        profiles[profile] = dict(trials=records, mean_score=sum(x['score'] for x in records)/len(records),
                                 representative=sorted(records, key=lambda x: x['score'])[1])
    assert all(x['batch_sequence'] == y['batch_sequence'] for x, y in
               zip(profiles['ground_sampling']['trials'], profiles['paired_height']['trials'], strict=True))
    profile = min(profiles, key=lambda name: profiles[name]['mean_score'])
    sealed = {path: digest(HERE / path) for path in ('build_matched.py', 'render_matched.py', 'dataset.py',
              'fit_head.py', 'assess.py', 'captures/train.json', 'captures/val.json')}
    write(RESULTS/'selection.json', dict(profile=profile, selected=profiles[profile]['representative'], profiles=profiles,
          audit=dict(train=train_audit, val=val_audit), previous=measure(initial, val), sealed=sealed,
          initial_head_sha256=digest(feet.RESULTS/'low/weights.pt'), elapsed_seconds=perf_counter()-clock))
    print('frozen choice', profile, flush=True)


if __name__ == '__main__':
    torch.set_num_threads(6)
    torch.set_num_interop_threads(1)
    fit()
