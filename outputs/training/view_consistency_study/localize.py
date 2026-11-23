"""Measure how shared pose cues change the frozen network's paired-view decisions."""
from collections import defaultdict

import torch

from study_data import HERE, feet, pairs, previous_head, source, write


@torch.no_grad()
def evaluate(runtime, model, observations):
    output = []
    for indices in pairs(observations.items):
        left, right = (observations.items[i] for i in indices)
        reference = left['target']
        asset = left['asset']
        mesh = runtime.constraints(asset)
        joints = torch.stack([mesh.surface(item['q'], item['t'])[1] for item in (left, right)])
        anchors = torch.stack([joints[:, list(ids)].mean(1) for ids in feet.BODY_JOINTS], dim=1)
        common_joints = joints.mean(0)
        prior = feet.context(asset, (left['original'] + right['original']) / 2.)
        condition = defaultdict(list)
        states = []
        for item in (left, right):
            states.append((item['original'] > 8.).tolist())
            _, crop, cameras = feet.local_images(item['folder'], item['records'], common_joints, asset['floor_z'])
            settings = (
                ('normal', item['low'], item['camera'], item['prior']),
                ('shared_height_prior', item['low'], item['camera'], prior),
                ('shared_crop_anchor', crop, cameras, item['prior']),
                ('shared_both', crop, cameras, prior),
            )
            for name, image, camera, height_prior in settings:
                logits, heights = model(image[None], camera[None], height_prior[None])
                predicted = feet.planted_heights(logits, heights)[0]
                condition[name].append(dict(raw=heights[0].tolist(), state=(predicted > 8.).tolist(),
                                            probability=logits[0].softmax(-1).tolist()))
        output.append(dict(id=left['record']['id'], action=left['record']['action'], appearance=left['appearance'],
                           truth=(reference > 8.).tolist(), initial_states=states,
                           initial_heights=[left['original'].tolist(), right['original'].tolist()],
                           anchor_difference_mm=((anchors[0]-anchors[1]).norm(dim=-1)*1000).tolist(),
                           conditions=dict(condition)))
    return output


def report(rows):
    summary = {}
    for condition in rows[0]['conditions']:
        group = []
        for row in rows:
            a, b = row['conditions'][condition]
            group.append((a['state'], b['state'], row['truth']))
        summary[condition] = dict(pairs=len(group), flips=sum(a != b for a,b,_ in group),
                                  both_correct=sum(a == b == target for a,b,target in group))
    return summary


if __name__ == '__main__':
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    runtime = feet.previous.Runtime()
    body, normal = feet.previous.load_model('conditioned')
    pilot, audit = source.load_split('pilot', runtime, body, normal)
    rows = evaluate(runtime, previous_head(), pilot)
    results = report(rows)
    write(HERE/'results/localization.json', dict(summary=results, audit=audit, pairs=rows,
          initial_state_flips=sum(a['initial_states'][0] != a['initial_states'][1] for a in rows)))
    print(results, flush=True)
