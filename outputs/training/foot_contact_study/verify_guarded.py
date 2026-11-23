"""Engineering replay of the collision gate on the already scored acceptance set."""
from collections import Counter

import numpy as np
import torch

from foot_model import HERE, RESULTS, read, write
from predict_feet import predict
from train_feet import metrics


def main():
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    frozen = read(RESULTS/'decision.json')
    cases = read(RESULTS/'physical_evaluation.json')['cases']
    outcomes = []
    fallbacks = []
    for item in cases:
        use = 'legacy'
        for name in ('foot_guided','stable','legacy'):
            candidate = item[name]
            if candidate['supported'] and (name!='foot_guided' or candidate['agreement_with_request'] is True):
                use = name
                break
        result = item[use]
        id_,look = item['id'],item['style']
        outcomes.append(dict(id=id_,style=look,mode=use,ground_truth_mm=item['ground_truth_mm'],**result))
        if use!='foot_guided':
            folder = HERE/'captures'/look/'cases'/id_/'views'
            name = read(folder/'registration.json')['furniture']
            raw = predict(folder,HERE/'furniture'/name,HERE/'demo'/f'fallback_{id_}_{look}','guarded')
            assert raw['used']==use and raw['collision_free'] and raw['seat_supported']
            fallbacks.append(dict(id=id_,style=look,selected=use,checks=raw))
    summary = metrics(torch.tensor([r['feet'] for r in outcomes]),torch.tensor([r['ground_truth_mm'] for r in outcomes]))
    summary.update(collision_free=sum(r['collision_free'] for r in outcomes),supported=sum(r['supported'] for r in outcomes),
        body_mm=float(np.mean([r['body_mm'] for r in outcomes])),modes=dict(Counter(r['mode'] for r in outcomes)))
    assert read(RESULTS/'decision.json')==frozen
    write(RESULTS/'guarded_replay.json',dict(summary=summary,cases=outcomes,verified_fallbacks=fallbacks))
    print(summary,flush=True)


if __name__=='__main__':
    main()
