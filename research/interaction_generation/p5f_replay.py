"""Instrument the original joint solver with no runtime or source policy changes."""

from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import inspect
from time import perf_counter
import sys
from unittest.mock import patch

import numpy as np

from . import p4_joint_search as joint
from .acceptance import SMPLX_MOUTH_BOUNDARY_EDGES, StaticVerifier, joint_prior
from .body import load_shape_pose
from .boundary_funnel import analyze, decode
from .geometry import SURFACE_EPS_M, check_meshes
from .p4_escape import bearing_lift, cad_violation, passes_transition, self_violation
from .p4_nearfield import FaceNeighborhood, fixed_decrease
from .p4_stage2_pilot import _pose_sha, _read, _sha, _write
from .p4_stage21_pilot import configure_threads
from .p4_support import SupportGate
from .p5c_batch_yield import ITERATIONS, OPTIONS, load_inputs
from .p5d_exact_search import measure_fast, trial_self_pairs
from .p5e_probe import cases
from .p5f_geometry import contacts_snapshot
from .solver import _ledger
from .solver_core import LocalModel, sample_atlas


GATE_MAP = {
    'depth_extent_ratchet': {'cad_ratchet', 'self_ratchet'},
    'new_label_pairs': {'new_label_pairs'},
    'fixed_corr_reject': {'fixed_corr_reject'},
    'support_gate': {'support_gate'},
    'cad_gate': {'cad_ratchet', 'cad_new'},
}
ALL_GATES = (*GATE_MAP, 'misses_eq_3')
DELTA_MM = .5


def gate_outcomes(reasons, progress):
    reasons = set(reasons)
    return sorted(key for key, bypass in GATE_MAP.items() if progress and reasons and reasons <= bypass)


def material_progress(before, after):
    cad, skin, number, gap = before
    cad2, skin2, number2, gap2 = after
    result = []
    if max(cad, skin)-max(cad2, skin2) >= DELTA_MM:
        result.append('maximum_depth')
    if number2 < number:
        result.append('missing_contact_count')
    if number and number2 <= number and gap-gap2 >= DELTA_MM:
        result.append('missing_contact_gap')
    return result


def _transition_reason(before, after, group):
    return None if passes_transition(before,after,allow_unchanged=True) else f'{group}_{"ratchet" if before.blocked else "new"}'


def _metrics(cad, skin, contacts):
    missing = [c['missing_gap_mm'] for c in contacts if c['role']!='clearance' and c['status']=='fail']
    return (1000*cad.depth, 1000*skin.depth, len(missing), max(missing, default=0.))


def _capture(local, verifier, q, t, compensations):
    captures, rounds, early, near = [], [], [], []
    source, first = inspect.getsourcelines(joint.run_joint)
    marks = {first+i: tag for i,line in enumerate(source) for tag,needle in (
        ('trial','ev.update(fixed_before='), ('iteration','r, jac = probes[0]'),
        ('damping','if misses == 3:')) if line.lstrip().startswith(needle)}
    if len(marks)!=3:
        raise ValueError('Frozen solver instrumentation markers changed')
    original = FaceNeighborhood.witnesses

    def count_witnesses(self, vertices, *, limit=80):
        all_faces = original(self, vertices, limit=None)
        near.append(dict(eligible_before_cap=len(all_faces.pairs), selected=min(limit,len(all_faces.pairs)), cap=limit))
        return type(all_faces)(all_faces.pairs[:limit], all_faces.support[:limit], all_faces.axes[:limit])

    def trace(frame, event, arg):
        if event=='call':
            return trace if frame.f_code is joint.run_joint.__code__ else None
        if event!='line' or frame.f_lineno not in marks:
            return trace
        a = frame.f_locals
        stage, i = a['stage'], a['iteration']
        if marks[frame.f_lineno]=='trial':
            if captures and captures[-1]['event'] is a['ev']:
                return trace
            qq, tt = (row[0].astype(np.float32) for row in a['model'].unpack(a['trial'][None,:]))
            captures.append(dict(event=a['ev'], q=qq, t=tt, state={key:a[key] for key in
                                 ('neighborhood','rig','vertices','active_regions','cad_prior','self_prior')},
                                 descending=fixed_decrease(a['a'],a['b'])))
        elif marks[frame.f_lineno]=='iteration':
            rounds.append(dict(stage=stage, iteration=i, damping=a['damping'], misses_before=a['misses'],
                               budget=a['budget'], witness=near[-1], witness_refreshes=len(near),
                               variables_joint_axis=a['model'].rotation_ids.tolist(), root_translation_axes=[0,1,2]))
        else:
            rounds[-1].update(damping_after=a['damping'], misses_after=a['misses'],
                              damping_times_four=not a['improved'], early_exit=a['misses']==3,
                              skipped_iterations=a['budget']-i-1 if a['misses']==3 else 0)
            if a['misses']==3 and i+1<a['budget']:
                early.append({key:a[key] for key in ('stage','iteration','budget','damping','x','probes','unit',
                    'fd','trust','bound','model','linear','lift','translation_limit','rot_limits','neighborhood',
                    'rig','vertices','active_regions','cad_prior','self_prior')})
        return trace

    previous = sys.gettrace()
    with patch.object(FaceNeighborhood,'witnesses',count_witnesses):
        try:
            sys.settrace(trace)
            states, receipt = joint.run_joint(local,verifier,q,t,max_iterations=ITERATIONS,
                                              compensation_joints=compensations,optimized=True)
        finally:
            sys.settrace(previous)
    return states, receipt, captures, rounds, early


def _early_candidates(state, cad, contacts):
    """Generate only iterations behind the original stop, anchored at its last iterate."""
    probes, x, model = (state[k] for k in ('probes','x','model'))
    r, jac = probes[0], (probes[1:]-probes[0]).T/state['fd']
    damping = state['damping']
    vertices, cad_prior = state['vertices'], state['cad_prior']
    lift = bearing_lift(vertices,cad,contacts) if state['stage']=='A' and cad_prior.blocked else None
    for i in range(state['iteration']+1,state['budget']):
        delta = np.linalg.solve(jac.T@jac+damping*state['unit'],-jac.T@r)
        step = delta/max(1.,float(np.max(abs(delta)/state['trust'])))
        if np.linalg.norm(step)<2.e-5 and lift is None:
            break
        moves = [(scale,scale*step,'gn') for scale in (1.,.5,.25,.125)]
        if lift is not None:
            moves[-1] = (1.,np.r_[np.zeros(model.lower_count),lift@model.body.model_to_chair.numpy()], 'bearing_lift')
        for scale, increment, source in moves:
            trial = np.clip(x+increment,-state['bound'],state['bound'])
            if state['stage']=='B':
                limit = state['translation_limit']
                trial[-3:] *= min(1.,limit/max(1.e-12,np.linalg.norm(trial[-3:])))
                for j in np.unique(model.rotation_ids[model.rotation_ids[:,0]<13,0]):
                    ids = np.flatnonzero(model.rotation_ids[:,0]==j)
                    trial[ids] *= min(1.,state['rot_limits'][ids[0]]/max(1.e-12,np.linalg.norm(trial[ids])))
            (a,b), _ = joint._joint_rows(model,np.stack((x,trial)),state['linear'])
            qq,tt = (row[0].astype(np.float32) for row in model.unpack(trial[None,:]))
            yield dict(event=dict(stage=state['stage'],iteration=i,scale=scale,proposal=source,damping=damping,
                                  fixed_before=float(a@a),fixed_trial=float(b@b)),
                       q=qq,t=tt,state=state,descending=fixed_decrease(a,b))
        damping *= 4


def _shadow(trial, case, verifier, origin, graph, support, start_contacts, *, early=False):
    q, t = trial['q'], trial['t']
    q0,t0 = origin
    v,j = decode(case.body,q,t)
    state, event = trial['state'], trial['event']
    if 'scoped_old_hits' in event:
        safe = event['decision']!='nearfield'
    else:
        safe,_,_ = joint._path_ok(state['neighborhood'],state['rig'],case.body,(q0,t0,state['vertices']),
                                  (q,t,v),state['active_regions'],optimized=True)
    cad_proof = check_meshes(v,case.body.faces,case.cad,body_opening_edges=SMPLX_MOUTH_BOUNDARY_EDGES)
    ca = cad_violation(v,case.body.faces,case.cad,cad_proof)
    body_proof = trial_self_pairs(verifier,v,q,t,graph)
    skin = self_violation(v,case.body.faces,body_proof['new_pairs'])
    introduced = sorted(set(body_proof['new_label_pairs'])-state['active_regions'])
    cad0, skin0 = state['cad_prior'], state['self_prior']
    geom = any(old.blocked and passes_transition(old,new) for old,new in ((cad0,ca),(skin0,skin)))
    contacts = contacts_snapshot(v,case.cad,graph)
    reasons = [reason for reason in (_transition_reason(cad0,ca,'cad'),_transition_reason(skin0,skin,'self')) if reason]
    if introduced: reasons.append('new_label_pairs')
    if not safe: reasons.append('nearfield')
    if v[:,2].min()<min(-SURFACE_EPS_M,state['vertices'][:,2].min()): reasons.append('ground')
    if cad_proof['status']=='uncertain': reasons.append('uncertain_cad')
    if not trial['descending'] and not geom: reasons.append('fixed_corr_reject')
    margin = measure_fast(v,j,case.cad,graph) if support.floor is not None else None
    if margin is not None and not support.accepts(margin): reasons.append('support_gate')
    before, after = _metrics(cad0,skin0,start_contacts), _metrics(ca,skin,contacts)
    progress = material_progress(before,after)
    gated = (['misses_eq_3'] if early and progress and not reasons else []) if early else gate_outcomes(reasons,progress)
    severe_tradeoff = (after[0]-before[0]>=DELTA_MM or after[1]-before[1]>=DELTA_MM or
                       after[2]>before[2] or after[3]-before[3]>=DELTA_MM)
    final = verifier.evaluate(q,t,case.cad,graph)['status'] if gated else None
    return dict(event=event, shadow_reasons=sorted(reasons), progress=progress, gate_off=gated,
                tradeoff=severe_tradeoff, original_certificate=final, candidate_sha256=_pose_sha(q,t),
                before=cad_self(cad0,skin0), after=cad_self(ca,skin), contact_metrics_before=before[2:],
                contact_metrics_after=after[2:], new_label_pairs=introduced, exact_self_pairs=len(body_proof['new_pairs']),
                contact_gaps_mm={f'{c["body_part"]}@{c["surface"]}':c['missing_gap_mm'] for c in contacts},
                support=None if margin is None else asdict(margin), naturalness=joint_prior(q)['status'])


def cad_self(cad, skin):
    return dict(cad=asdict(cad), self_intersection=asdict(skin))


def _same_trace(expected, received):
    if len(expected)!=len(received):
        return False
    for a,b in zip(expected,received,strict=True):
        if set(a)!=set(b):
            return False
        for k,v in a.items():
            if isinstance(v,float):
                if not np.isclose(v,b[k],rtol=1.e-10,atol=1.e-12): return False
            elif v!=b[k]: return False
    return True


def distinct_trials(trials):
    """A multiline residual call can emit more than one Python line event."""
    found = {}
    for row in trials:
        event = row['event']
        key = tuple(event[k] for k in ('stage','iteration','scale','proposal'))
        existing = found.setdefault(key, row)
        if existing!=row:
            raise ValueError(f'Conflicting receipts for trial {key}')
    return list(found.values())


def gate_tally(rows):
    totals = {gate:Counter() for gate in ALL_GATES}
    for row in rows:
        for trial in distinct_trials(row['trials'])+distinct_trials(row['extra_trials']):
            for gate in trial['gate_off']:
                totals[gate].update(dict(steps=1, arm_steps=len(row['arms']),
                                         tradeoffs=trial['tradeoff'], cert_pass=trial['original_certificate']=='pass'))
    return totals


def _worker(case_id, pack, root, output):
    model, manifest, _ = load_inputs()
    case = next(c for c in cases(model,manifest) if c.id==case_id)
    verifier = StaticVerifier(case.body, **OPTIONS)
    binding = _read(root/'input-lock.json')['cases'][case.id]
    graph = binding['solved_graph']
    decision = analyze(case.body,case.cad,*case.raw,case.graph,case.spec)
    if list(decision.contacts)!=graph:
        raise ValueError(f'P5E contact graph changed for {case_id}')
    obs = [dict(o,confidence=o.get('confidence',1.)*decision.posture_weight)
           if o['segment'] in {'torso','left_thigh','right_thigh'} else o for o in case.observations]
    results = []
    for digest, arms in pack.items():
        folder = root/'cases'/case_id
        arm = arms[0]
        archive = _read(folder/'results.json')['arms']
        start = folder/f'{arm}-start.npz'
        q,t,betas = load_shape_pose(start)
        src_sha = _sha(start)
        if _pose_sha(q,t)!=digest or not np.array_equal(betas,case.body.betas.numpy()):
            raise ValueError(f'P5E start or betas changed in {case_id}/{arm}')
        local = LocalModel(case.body,case.cad,sample_atlas(case.body),list(graph),obs,case.axes,q,t,_ledger(),
                           thigh_atlas=verifier.thigh_atlas)
        states, meta, captured, rounds, stops = _capture(local,verifier,q,t,decision.unlocked_joints)
        if len(states)!=1 or any(not _same_trace(archive[a]['search']['events'],meta['events']) for a in arms):
            raise ValueError(f'Replay diverged from P5E events in {case_id}/{arms}')
        if _sha(start)!=src_sha:
            raise ValueError('Archive start changed during diagnostic')
        contacts0 = contacts_snapshot(decode(case.body,q,t)[0],case.cad,graph)
        support = SupportGate()
        initial = meta['support_initial']
        if initial['feasible']:
            support.current = support.peak = initial['margin_mm']
        trials = [_shadow(row,case,verifier,(q,t),graph,support,contacts0) for row in captured]
        for shadow in trials:
            decision_key = shadow['event']['decision']
            compatible = {'cad':{'cad_new','cad_ratchet','uncertain_cad'}, 'self':{'self_new','self_ratchet','new_label_pairs'},
                          'fixed_correspondence':{'fixed_corr_reject'}, 'support':{'support_gate'},
                          'nearfield':{'nearfield'},'ground':{'ground'}}
            if not compatible[decision_key].intersection(shadow['shadow_reasons']):
                raise ValueError(f'Shadow did not reproduce original {decision_key}: {case_id}/{arm}')
        extras = [c for stop in stops for c in _early_candidates(stop,case.cad,local.contact)]
        extra_trials = [_shadow(row,case,verifier,(q,t),graph,support,contacts0,early=True) for row in extras]
        trial_path = output/'replay'/case_id/f'{arm}-trials.npz'
        trial_path.parent.mkdir(parents=True,exist_ok=True)
        np.savez(trial_path,q=[c['q'] for c in captured+extras],t=[c['t'] for c in captured+extras],betas=betas)
        row=dict(id=case_id, representative=arm, arms=arms, pose_sha256=digest, source_npz_sha256=src_sha,
                 rounds=rounds, trials=trials, extra_trials=extra_trials, input_contacts=contacts0,
                 support=initial, archive_trace_match=True)
        _write(trial_path.with_suffix('.json'),row)
        results.append(row)
        print(f'Replayed {case_id}/{arm}: {len(trials)} original, {len(extras)} early-exit counterfactual trials',flush=True)
    return results


def replay(root, output, workers):
    began = perf_counter()
    lock = _read(root/'input-lock.json')
    grouped = defaultdict(lambda:defaultdict(list))
    for case_id, plants in lock['cases'].items():
        archive = _read(root/'cases'/case_id/'results.json')['arms']
        for arm,item in archive.items():
            if item['search']['accepted_steps']==0:
                if not item['search']['events'] or item['search']['timed_out']:
                    raise ValueError(f'P5E did not archive a complete zero-step trace: {case_id}/{arm}')
                grouped[case_id][plants['poses'][arm]['sha256']].append(arm)
    assert sum(len(arms) for seeds in grouped.values() for arms in seeds.values())==12
    jobs = [(case_id, dict(seeds), root, output) for case_id,seeds in grouped.items()]
    _write(output/'replay-input-lock.json',dict(source_lock_sha256=_sha(root/'input-lock.json'),
            source_results_sha256={case:_sha(root/'cases'/case/'results.json') for case in grouped},
            iteration_budget=ITERATIONS, gate_map={k:sorted(v) for k,v in GATE_MAP.items()},
            progress_depth_or_gap_mm=DELTA_MM, zero_step_arms=12, grouped={k:dict(v) for k,v in grouped.items()}))
    if workers>1:
        with ProcessPoolExecutor(workers,initializer=configure_threads) as pool:
            futures = [pool.submit(_worker,*job) for job in jobs]
            batches = [f.result() for f in futures]
    else:
        batches = [_worker(*job) for job in jobs]
    rows = [r for batch in batches for r in batch]
    _write(output/'replay-summary.json',dict(arms=12,independent_starts=len(rows), seconds=perf_counter()-began,
           totals=gate_tally(rows), results=rows))
