"""Two signed float32 perturbations around eight fixed previous cases."""
import torch

from foot_model import HERE, PRIOR, RESULTS, base, geometry, local_cameras, previous, read, write
from stable_fit import canonical, fit

CASES = (
    ('bench_test','bench_test_03_right','plain'),
    ('bench_test','bench_test_01_combined','plain'),
    ('bench_test','bench_test_02_left','varied'),
    ('bench_test','bench_test_02_base','varied'),
    ('bed_test','bed_test_01_reach','plain'),
    ('bed_test','bed_test_02_base','plain'),
    ('bed_test','bed_test_03_combined','varied'),
    ('bed_test','bed_test_01_right','varied'),
)


def evaluate():
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    runtime = previous.Runtime()
    network,normal = previous.load_model('conditioned')
    examples = []
    with torch.no_grad():
        for asset_id,case,look in CASES:
            folder = PRIOR/'captures'/look/'cases'/case/'views'
            asset = geometry(PRIOR/'furniture'/asset_id)
            transform = read(folder/'registration.json')['world_from_furniture']
            records = sorted(local_cameras(read(folder/'cameras.json'),transform),key=lambda x:x['id'])
            examples.append((case,look,asset,runtime.tokens(folder,records,asset)))
        batch_q,batch_t,batch_logit = previous.decode(network,torch.stack([x[-1] for x in examples]),normal)
    results = []
    for i,(case,look,asset,tokens) in enumerate(examples):
        with torch.no_grad():
            q,t,contact = previous.decode(network,tokens[None],normal)
        q,t,contact = q[0],t[0],contact[0]
        pose_axis = (torch.arange(q.numel()).reshape(q.shape)%2)*2-1
        pos_axis = t.new_tensor([1.,-1.,1.])
        variants = [('single',q,t,contact),('batch',batch_q[i],batch_t[i],batch_logit[i])]
        variants.extend((name,q+sign*1e-7*pose_axis,t+sign*1e-7*pos_axis,contact)
                        for name,sign in (('minus',-1.),('plus',1.)))
        item = dict(case=case,style=look,variants={})
        for name,pose,position,logit in variants:
            item['variants'][name] = {}
            for mode,solver in (('legacy',runtime.refine),('stable',fit)):
                fixed,trans,check = (solver(pose,position,tokens,asset,logit) if mode=='legacy'
                    else solver(runtime,pose,position,tokens,asset,logit))
                item['variants'][name][mode] = dict(collision_free=check['collision_free'],seat=check['seat_supported'],
                    method=check['method'],foot_mm=previous.foot_heights(check['final']).tolist(),
                    max_shift_mm=(trans-t).abs().max().item()*1000.)
        results.append(item)
        print(case,'stability checked',flush=True)
    aggregate = {}
    for mode in ('legacy','stable'):
        collisions_crossed = 0
        decisions_crossed = 0
        passes = 0
        maximum_foot = 0.
        for row in results:
            cases = [v[mode] for v in row['variants'].values()]
            collisions_crossed += len({v['collision_free'] for v in cases})>1
            decisions_crossed += len({(v['collision_free'],v['seat']) for v in cases})>1
            heights = torch.tensor([v['foot_mm'] for v in cases])
            maximum_foot = max(maximum_foot,float((heights.amax(0)-heights.amin(0)).max()))
            passes += all((v['collision_free'] and v['seat']) for v in cases)
        aggregate[mode] = dict(cases=len(results),changed_collision_cases=collisions_crossed,
            changed_collision_or_seat_cases=decisions_crossed,passed_all_variants_cases=passes,
            max_sole_height_range_mm=maximum_foot)
    write(RESULTS/'stability.json',dict(perturbation=1e-7,summary=aggregate,cases=results))
    print(aggregate,flush=True)


if __name__=='__main__':
    evaluate()
