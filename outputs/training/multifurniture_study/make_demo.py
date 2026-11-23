"""Show a verified example from each held-out furniture without changing scores."""
import torch

from predict import HERE, RESULTS, predict, read, write


def main():
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    decision = read(RESULTS/'decision.json')
    mode = decision['validation_selected']
    cases = read(RESULTS/'evaluation.json')[mode]['furniture']['cases']
    selected = {}
    for kind in ('bed','bench'):
        usable = [r for r in cases if r['kind']==kind and r['style']=='varied' and r['after']['collision_free']
                  and r['after']['seat'] and r['after']['lift_correct']==2]
        choices = [r for r in usable if r['action']=='combined'] or usable
        if not choices:
            raise ValueError(f'No verified {kind} demonstration case')
        chosen = min(choices,key=lambda r:r['id'])
        input_dir = HERE/'captures'/chosen['style']/'cases'/chosen['id']/'views'
        output = HERE/'demo'/kind
        asset = read(input_dir/'registration.json')['furniture']
        result = predict(input_dir,HERE/'furniture'/asset,output,mode)
        assert result['collision_free'] and result['seat_supported']
        selected[kind] = dict(case=chosen['id'],furniture=asset,mode=mode,measures=chosen['after'])
    write(HERE/'demo/selected_examples.json',selected)
    print(selected,flush=True)


if __name__=='__main__':
    main()
