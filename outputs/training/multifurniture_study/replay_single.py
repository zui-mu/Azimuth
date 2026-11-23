"""Audit whether individual inference reproduces the sealed batched evaluation."""
from pathlib import Path

import torch

from verify import study
from predict import HERE, RESULTS, Runtime, decode, load_model, read, write


def run():
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    runtime = Runtime()
    summary = read(RESULTS/'evaluation.json')
    decision = read(RESULTS/'decision.json')
    requested = decision['validation_selected']
    model,normal = load_model(requested)
    assets = study.asset_table()
    data = {
        'furniture':study.capture(runtime,HERE,study.rows(HERE,'test'),assets),
        'chair':study.capture(runtime,study.OLD_REGRESSION,study.rows(study.OLD_REGRESSION,'examples'),assets),
    }
    changes = {}
    for group,capture in data.items():
        original = {(row['id'],row['style']):row for row in summary[requested][group]['cases']}
        differences = []
        results = []
        initial_error = 0.
        for style,look in enumerate(study.base.STYLES):
            tokens = capture.tokens[:,style]
            with torch.no_grad():
                batch_q,batch_t,_ = decode(model,tokens,normal)
            for index,item in enumerate(capture.rows):
                with torch.no_grad():
                    q,t,contact = decode(model,tokens[index:index+1],normal)
                initial_error = max(initial_error,float((t[0]-batch_t[index]).abs().max())*1000.)
                asset = assets[capture.ids[index]]
                pose,trans,checks = runtime.refine(q[0],t[0],tokens[index],asset,contact[0] if contact is not None else None)
                final = study.measures(runtime,pose,trans,asset,item,capture.joints[index],checks['final'],capture.cameras[index])
                initial = study.measures(runtime,q[0],t[0],asset,item,capture.joints[index],checks['initial'],capture.cameras[index])
                old = original[item['id'],look]
                result = dict(id=item['id'],style=look,before=initial,after=final)
                results.append(result)
                if (old['after']['collision_free'],old['after']['seat'])!=(final['collision_free'],final['seat']):
                    differences.append(dict(case=item['id'],style=look,batch=old['after'],single=final,
                        translation_delta_mm=float((t[0]-batch_t[index]).abs().max())*1000.,
                        rotation_delta_rad=float((q[0]-batch_q[index]).abs().max())))
        changes[group] = dict(total=len(results),collision_free=sum(r['after']['collision_free'] for r in results),
            valid_seated=sum(r['after']['collision_free'] and r['after']['seat'] for r in results),
            maximum_initial_translation_delta_mm=initial_error,differences=differences,cases=results)
        print(group,{k:v for k,v in changes[group].items() if k!='cases'},flush=True)
        write(RESULTS/'single_input_replay.json',dict(mode=requested,groups=changes))
    assert read(RESULTS/'decision.json')==decision


if __name__=='__main__':
    run()
