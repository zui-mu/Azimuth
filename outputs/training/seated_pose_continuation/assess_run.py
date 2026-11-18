"""Evaluate the selected training run with and without the existing geometric refinement."""
from pathlib import Path
import sys

from PIL import Image
import torch

import train

HERE = Path(__file__).resolve().parent
REFINEMENT = HERE.with_name('full_body_refinement_study')
sys.path.insert(0,str(REFINEMENT))
import assess
from refine import Refiner

base = train.base


def verify_receipts():
    digest = base.shared.lift.digest
    receipt = base.read(train.RESULTS/'development_sha256.json')
    project = HERE.parents[2]
    for name, stamp in receipt.items():
        assert digest(project/name)==stamp,name
    decision = train.load_decision()
    for name, metadata in decision['runs'].items():
        folder = train.RESULTS/name
        assert digest(folder/'weights.pt')==metadata['sha256']
        assert digest(folder/'weights_last.pt')==metadata['last_sha256']
        history = base.read(folder/'history.json')
        assert [entry['step'] for entry in history]==[100,200,300,400]
        expected = min([dict(step=0,validation=decision['validation_source']),
                        *(entry for entry in history if entry['eligible'])],
                       key=lambda entry:train.rank(entry['validation']))
        assert metadata['selected_step']==expected['step'] and metadata['validation']==expected['validation']
    expected = min(decision['runs'],key=lambda name:train.rank(decision['runs'][name]['validation']))
    if decision['runs'][expected]['selected_step']==0:
        expected = 'source'
    assert decision['selected']==expected
    return len(receipt)


def acceptance_rows():
    digest = base.shared.lift.digest
    manifest = HERE/'references/examples.json'
    rows = base.read(manifest)['examples']
    prior = base.rows('train')+base.rows('val')+base.rows('test')+base.read(REFINEMENT/'references/examples.json')['examples']
    assert len(rows)==24 and len({row['family'] for row in rows})==4
    assert {row['family'] for row in rows}.isdisjoint(row['family'] for row in prior)
    assert {row['reference_sha256']['pose.npz'] for row in rows}.isdisjoint(row['reference_sha256']['pose.npz'] for row in prior)
    earlier_rigs = [base.S/'captures/plain/cases'/base.rows(role)[0]['id']/'views/cameras.json' for role in ('train','val','test')]
    earlier_rigs.append(REFINEMENT/'captures/plain/cases'/prior[-1]['id']/'views/cameras.json')
    earlier_cameras = [(c['K'],c['R'],c['t']) for path in earlier_rigs for c in base.read(path)]
    fingerprints = {str(manifest.relative_to(HERE)):digest(manifest)}
    for row in rows:
        for name,stamp in row['reference_sha256'].items():
            path = HERE/'references/cases'/row['id']/'reference'/name
            assert digest(path)==stamp
            fingerprints[str(path.relative_to(HERE))] = stamp
    for style in base.STYLES:
        folder = HERE/'captures'/style
        plan_path = folder/'acceptance_plan.json'
        report = base.read(folder/'acceptance_report.json')
        assert report['chair_preserved'] and report['complete'] and report['image_count']==72
        assert digest(plan_path)==report['capture_plan_sha256']
        cameras = base.read(plan_path)['camera_records']
        assert len(cameras)==3 and all((c['K'],c['R'],c['t']) not in earlier_cameras for c in cameras)
        expected = set()
        for row in rows:
            views = folder/'cases'/row['id']/'views'
            assert base.read(views/'cameras.json')==cameras
            fingerprints[str((views/'cameras.json').relative_to(HERE))] = digest(views/'cameras.json')
            expected.update((views/c['image']).relative_to(folder).as_posix() for c in cameras)
        assert expected==set(report['images_sha256'])
        for key,stamp in report['images_sha256'].items():
            path = folder/key
            assert digest(path)==stamp
            with Image.open(path) as picture:
                assert picture.size==(256,192)
                picture.verify()
            fingerprints[str(path.relative_to(HERE))] = stamp
    base.write(train.RESULTS/'acceptance_sha256.json',fingerprints)
    return rows


def summarize(cases):
    summary = assess.summarize(cases)
    for phase in ('initial','final'):
        summary[phase]['valid_seated'] = sum(row[phase]['collision_free'] and row[phase]['seat_supported'] for row in cases)
    return summary


def compare(source, candidate):
    return dict(collision_not_worse=candidate['collision_free']>=source['collision_free'],
                at_least_one_gain=(candidate['valid_seated']>source['valid_seated'] or
                                   candidate['joint_error_mm']<source['joint_error_mm']-.1),
                motion_preserved=candidate['joint_error_mm']<=source['joint_error_mm']+.5,
                contact_preserved=candidate['valid_seated']>=source['valid_seated']-1,
                lift_preserved=candidate['lift_accuracy']>=source['lift_accuracy']-.05,
                foot_height_preserved=candidate['height_mae_mm']<=source['height_mae_mm']+1.)


def run():
    verified_count = verify_receipts()
    decision = train.load_decision()
    decision_hash = base.shared.lift.digest(train.RESULTS/'decision.json')
    refined_path = train.RESULTS/'refined_validation.json'
    refined = base.read(refined_path)
    refined_hash = base.shared.lift.digest(refined_path)
    assert base.shared.lift.digest(HERE/'refined_validation_rules.md')==refined['rules_sha256']
    selection = 'refined_candidate' if refined['selected']!='source' else decision['selected']
    datasets = [
        ('older_regression',base.S,base.rows('test')),
        ('recent_regression',REFINEMENT,base.read(REFINEMENT/'references/examples.json')['examples']),
        ('acceptance',HERE,acceptance_rows()),
    ]
    refiner = Refiner()
    results = {}
    for mode in dict.fromkeys(('source',selection)):
        refiner.model,refiner.normal=train.load_model(mode)
        results[mode] = {}
        for name,folder,rows in datasets:
            cases=assess.evaluate(refiner,folder,rows)
            summary=summarize(cases)
            results[mode][name]=dict(summary=summary,cases=cases)
            print(mode,name,summary,flush=True)
    source = results['source']['acceptance']['summary']['final']
    candidate = results[selection]['acceptance']['summary']['final']
    gates = compare(source,candidate)
    publish = selection if all(gates.values()) else 'source'
    assert base.shared.lift.digest(train.RESULTS/'decision.json')==decision_hash
    assert base.shared.lift.digest(refined_path)==refined_hash
    base.write(train.RESULTS/'evaluation.json',dict(verified_development_records=verified_count,
        selected=selection,decision_sha256=decision_hash,refined_validation_sha256=refined_hash,acceptance_gates=gates,
        recommended=publish,results=results))
    refiner.model,refiner.normal=train.load_model(publish)
    example = HERE/'captures/varied/cases/full_acceptance_01_combined/views'
    checks=refiner.predict(example,HERE/'demo/selected')
    print('recommended',publish,'example',checks['collision_free'],checks['seat_supported'],flush=True)


if __name__ == '__main__':
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    run()
