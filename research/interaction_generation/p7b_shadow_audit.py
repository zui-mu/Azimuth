"""Offline P7B shadow receipts over explicitly selected development archives."""

import argparse
from collections import Counter
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from subprocess import check_output
from time import perf_counter

import numpy as np

from .acceptance import StaticVerifier
from .b_contact_patch import WINDOWS_MM, contact_patch, support_ranges
from .b_fold_audit import audit_pairs
from .b_shadow_controls import DEPTHS_MM, area_controls, fold_controls
from .body import load_shape_pose
from .boundary_funnel import decode
from .p4_stage2_pilot import AUDIT, _pose_sha, _read, _sha, _write
from .p4_stage21_pilot import configure_threads
from .p5c_batch_yield import OPTIONS, load_body
from .p5d_autopsy import region
from .p5f2_batch import read_rows
from .p5f_search import ResearchOptions
from .p6a_area import area_audit
from .p6a_audit import ARCHIVES, CASES, _verified
from .p6b_kit import table_inputs


P6A = AUDIT/'p6a-chair-audit-and-witness-20261201T090420Z'
P6C = AUDIT/'p6c-table-brace-closure-20261201T150227Z'
SHAPES = ('short_slender','neutral','tall_robust')
OFF = ResearchOptions(False,False,False,False)


def _pose(body, path, digest):
    q,t,b = load_shape_pose(path)
    if _pose_sha(q,t) != digest or not np.array_equal(b,body.betas.numpy()):
        raise ValueError(f'Archived pose or shape identity differs: {path}')
    return q,t


def _verify_certificate(current, archived):
    for key in ('status','checks'):
        if current[key] != archived[key]:
            raise ValueError(f'Frozen certificate changed: {key}')
    for group, keys in (('cad', ('surface_pairs','inside_body_ids','inside_cad_ids')),
                        ('self_intersection', ('new_pairs','new_label_pairs'))):
        for key in keys:
            if current[group][key] != archived[group][key]:
                raise ValueError(f'Frozen certificate changed: {group}/{key}')


def _measure_area(body, vertices, cad, contacts, certificate):
    labels = body.weights.numpy().argmax(axis=1)
    rows = certificate['contacts']
    keys = ('body_part','role','surface')
    for edge, row in zip(contacts, rows, strict=True):
        if any(edge[k] != row[k] for k in keys):
            raise ValueError('Certified contacts are not aligned with declarations.')
    lp = support_ranges(certificate['support']['estimated_com_m'], rows)
    result = []
    for i, edge in enumerate(contacts):
        if edge['role'] not in ('touch','support'):
            continue
        patch = contact_patch(vertices,body.faces,labels,cad,edge,certificate['cad'])
        result.append(dict(part=edge['body_part'], surface=edge['surface'], role=edge['role'],
                           original_contact_status=rows[i]['status'], geometry=patch, statics=lp[i]))
    return result


def _measure_fold(verifier, vertices, receipt, model_sha, *, variant):
    pairs = receipt['new_pairs']
    labels = [verifier.face_labels[pair].tolist() for pair in pairs]
    if [sorted(row) for row in labels] != receipt['new_label_pairs'] or len(pairs) != receipt['new_pair_count']:
        raise ValueError('Frozen label order or blocker count is inconsistent.')
    body = verifier.body
    digest = sha256(body.betas.numpy().astype('<f4').tobytes()).hexdigest()
    measure = audit_pairs(vertices,body.faces,body.weights.numpy().argmax(axis=1),pairs,labels,
                          shape_identity=dict(model_sha256=model_sha,betas_sha256=digest),
                          rest_pairs=verifier.baseline_pairs)
    out = measure['pairs']
    zones = Counter()
    for row in out:
        row['anatomical_pair'] = region(*row['labels'])
        zones[row['anatomical_pair']] += 1
    maximum = max((r['geometry']['max_local_depth_mm'] for r in out
                   if r['geometry']['max_local_depth_mm'] is not None),default=0.)
    return dict(variant=variant, frozen_status=receipt['status'], frozen_raw_pairs=receipt['raw_pairs'],
                frozen_blockers=len(out), geometric_replay_hits=sum(r['geometry']['intersection'] in
                    ('segment','point','coplanar_area') for r in out),
                unknown_receiver_checks=sum(side['status']=='unknown' for row in out for side in row['inside']),
                max_local_depth_mm=maximum, anatomical_counts=zones, **measure)


def run(output):
    started = perf_counter()
    model, table, source = table_inputs()
    model_hash = source['model']['model_sha256']
    occupied = asdict(OFF)
    if any(occupied.values()) or occupied != asdict(ResearchOptions()):
        raise ValueError('The frozen P5F baseline must remain OFF.')
    a_lock, a_model, cads, _ = _verified(P6A)
    if _sha(a_model) != model_hash or a_lock['switches'] != occupied:
        raise ValueError('P6A and P6C baseline/model mismatch.')
    output.mkdir()
    files = {}

    def track(path):
        files[str(path)] = _sha(path)
        return path

    def read(path):
        return _read(track(path))

    read(P6A/'input-lock.json')
    read(P6C/'input-lock.json')
    c_run = read(P6C/'run.json')
    bodies = {name: StaticVerifier(load_body(model,name)[0],**OPTIONS) for name in SHAPES}
    table_results = []
    for row in c_run['rows']:
        if row['arm'] != 'A_clean_multi':
            continue
        name, selected = row['shape'], row['selected']
        if selected != 'coupled_palm_foot_reach':
            raise ValueError('P7B expects the P6C delivered coupled start.')
        folder = P6C/name/'A_clean_multi'
        expected = read(folder/'selected-certificate.json')
        verifier = bodies[name]
        q,t = _pose(verifier.body,track(folder/f'{selected}-final.npz'),row['selected_sha256'])
        trial = next(c for c in row['candidates'] if c['name'] == selected)
        contacts = trial['boundary']['contacts']
        proof = verifier.evaluate(q,t,table,contacts)
        _verify_certificate(proof,expected)
        _measure = _measure_area(verifier.body,decode(verifier.body,q,t)[0],table,contacts,proof)
        for edge in _measure:
            actual = edge['geometry']['original_cm2']
            if not np.isclose(actual,trial['area_cm2'][edge['part']],rtol=0.,atol=1.e-8):
                raise ValueError('The legacy three-vertex area did not reproduce P6C.')
        table_results.append(dict(shape=name,original_certificate=proof['status'],
                                  pose_sha256=row['selected_sha256'],contacts=_measure))
    if len(table_results) != 2:
        raise ValueError('P6C archive must supply two delivered shapes.')

    expected_area = {(row['archive'],row['id']):row for row in read(P6A/'area'/'results.json')}
    chair_results = []
    chair_verifier = bodies['neutral']
    for archive, folder in ARCHIVES.items():
        rows = [row for row in read_rows(track(folder/'batch'/'attempts.jsonl')) if row['id'] in CASES]
        if {row['id'] for row in rows} != set(CASES):
            raise ValueError('Missing P6A chair archive endpoints.')
        for row in rows:
            tag = (archive,row['id'])
            old = expected_area[tag]
            q,t = (np.asarray(row[key],dtype=np.float32) for key in ('q','t'))
            if _pose_sha(q,t) != old['pose_sha256'] or _pose_sha(q,t) != row['pose_sha256']:
                raise ValueError('P6A chair pose hash changed.')
            cad,contacts = cads[row['cad']],row['decision']['contacts']
            proof = chair_verifier.evaluate(q,t,cad,contacts)
            if proof['status'] != old['strict'] or proof['checks'] != old['archived_checks']:
                raise ValueError('The frozen chair checks differ from P6A.')
            vertices = decode(chair_verifier.body,q,t)[0]
            all_patches = _measure_area(chair_verifier.body,vertices,cad,contacts,proof)
            patch = next(r for r in all_patches if (r['part'],r['surface']) == ('pelvis','seat'))
            edge = next(e for e in contacts if (e['body_part'],e['surface']) == ('pelvis','seat'))
            body = chair_verifier.body
            replay, _ = area_audit(vertices,body.faces,body.weights.numpy().argmax(axis=1),cad,edge)
            if any(abs(replay['clipped'][str(mm)]['cm2']-old['area']['clipped'][str(mm)]['cm2']) > 1.e-8
                   for mm in WINDOWS_MM):
                raise ValueError(f'The original P6A numerical path did not reproduce: {tag!r}')
            geom = patch['geometry']
            errors = {str(mm):geom['curve'][str(mm)]['cm2']-old['area']['clipped'][str(mm)]['cm2']
                      for mm in WINDOWS_MM}
            # P6A interpolates the first clipping edge from float32 skin. The
            # independent float64 path must still agree well below 0.01 cm².
            if any(abs(e)>1.e-4 for e in errors.values()) or not np.isclose(
                    geom['original_cm2'],old['area']['production_cm2'],atol=1.e-8,rtol=0.):
                raise ValueError(f'Continuous area differs from P6A: {tag!r}, {errors}')
            lp = patch['statics']
            if (lp['without_group_status'] != old['lp']['without_seat']
                    or any((lp[f'{k}_normal_load_ratio'] is not None) != (old['lp'][f'{k}_load_ratio'] is not None)
                           or (lp[f'{k}_normal_load_ratio'] is not None and
                               abs(lp[f'{k}_normal_load_ratio']-old['lp'][f'{k}_load_ratio']) > 1.e-7)
                           for k in ('min','max'))):
                raise ValueError(f'Seat normal-load interval differs from P6A: {tag!r}')
            chair_results.append(dict(archive=archive,id=row['id'],original_certificate=proof['status'],
                                      pose_sha256=row['pose_sha256'],p6a_area_delta_cm2=errors,
                                      p6a_exact_numeric_replay=True,seat=patch,contacts=all_patches))

    upright, blind = [], []
    for name, verifier in bodies.items():
        for stance in ('T','A'):
            q,t = np.zeros((55,3),dtype=np.float32),np.zeros(3,dtype=np.float32)
            if stance == 'A':
                q[[16,17],2] = np.deg2rad([-35.,35.])
            mesh,joints = decode(verifier.body,q,t)
            proof = verifier._self_intersection(mesh,q,t,exhaustive=True)
            delta = joints[[18,19]]-joints[[16,17]]
            elevation = np.rad2deg(np.arctan2(delta[:,2],np.linalg.norm(delta[:,:2],axis=1)))
            upright.append(dict(shape=name,pose=stance,pose_sha256=_pose_sha(q,t),upper_arm_elevation_deg=elevation,
                                evidence=_measure_fold(verifier,mesh,proof,model_hash,variant='upright_control')))
    for item in a_lock['probes']:
        cad_id,shape,action = item['target']
        target = '__'.join(item['target'])
        folder = P6A/'probes'/target
        data = read(folder/'results.json')
        expected = read(folder/'review-certificate.json')
        archived = next(row for row in data['rows'] if row['id'] == data['reviewed'])
        archive_pose = 'witness.npz' if data['is_witness'] else 'best-within-bounds.npz'
        verifier = bodies[shape]
        q,t = _pose(verifier.body,track(folder/archive_pose),archived['pose_sha256'])
        mesh = decode(verifier.body,q,t)[0]
        check = verifier._self_intersection(mesh,q,t,exhaustive=True)
        if check['new_pairs'] != expected['self_intersection']['new_pairs']:
            raise ValueError('The blinded archived pose did not reproduce the frozen blocker list.')
        # The current bench/chair/brace certificates have no active thigh contacts.
        fold = _measure_fold(verifier,mesh,expected['self_intersection'],model_hash,variant='blind_archive')
        error = fold['max_local_depth_mm']-archived['depth_max_mm']
        if abs(error)>1.e-8 or fold['frozen_blockers'] != archived['self_pairs']:
            raise ValueError(f'P6A original depth or blocker count differs for {action}.')
        blind.append(dict(id=target, pose_sha256=archived['pose_sha256'], independent_label=None,
                          p6a_max_depth_mm=archived['depth_max_mm'], evidence=fold))

    neutral = bodies['neutral'].body
    joints = decode(neutral,np.zeros((55,3),dtype=np.float32),np.zeros(3,dtype=np.float32))[1]
    controls = dict(area=area_controls(),fold=fold_controls(joints))
    if not all(x['pass_measurement'] for x in controls['area']) or not all(
            x['detected'] for key in ('sweep','extra') for x in controls['fold'][key]) or not controls['fold']['cad']['detected']:
        _write(output/'controls.json',controls)
        raise ValueError('A preregistered analytic measurement control failed.')
    for name,data in (('p6c-planar',table_results),('p6a-planar',chair_results),('controls',controls),
                      ('upright',upright),('p6a-blind',blind)):
        _write(output/f'{name}.json',data)
    package = Path(__file__).parent
    head = check_output(['git','rev-parse','HEAD'],cwd=package,text=True).strip()
    _write(output/'receipt.json',dict(mode='b-calibration-shadow',head_at_run=head,p5f_switches=occupied,
           model=source['model'], archive_sha256=files, planar_windows_mm=WINDOWS_MM, negative_advances_mm=DEPTHS_MM,
           source_sha256={name:_sha(package/name) for name in ('b_contact_patch.py','b_fold_audit.py','b_shadow_controls.py',
              'p7b_shadow_audit.py','acceptance.py','dual_track_evaluator.py','p5d_exact_search.py')},
           solver_calls=0, default_output_feedback=False, elapsed_s=perf_counter()-started))
    print(f'P7B shadow receipts: {output}',flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--b-calibration-shadow',action='store_true',required=True)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args(argv)
    output = args.output.resolve()
    if output.parent != AUDIT.resolve() or not output.name.startswith('p7b-shadow-audit-'):
        parser.error('Use a new p7b-shadow-audit-* directory under outputs/local_audit.')
    configure_threads()
    run(output)


if __name__ == '__main__':
    main()
