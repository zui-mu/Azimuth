"""Run the fixed offline P4 stage-two pilot and write a new audit receipt."""

import argparse
from collections import Counter
from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime, timezone
from hashlib import file_digest, sha256
import importlib.util
import json
import os
from pathlib import Path
from subprocess import list2cmdline
import sys
from time import perf_counter

import numpy as np

from .p4_protection import CertifiedCandidate, protect


ROOT = Path(__file__).resolve().parents[2]
AUDIT = ROOT / 'outputs' / 'local_audit'
CHAIR_ARCHIVE = AUDIT / 'p3-cad-aware-chair-init-20261129T181000Z'
STAGE1 = AUDIT / 'p4-stage1-20261130T084923Z'
CORPUS = AUDIT / 'exp2-ai-noise-stress-bench-20261128T064105Z' / 'corpus.json'
CHAIRS = ('chair_cross_plinth_noarm_dev', 'chair_side_panel_arm_dev')
# Fixed before running either solver. Two shapes/poses per action family and all five disturbance levels.
PROBES = (
    ('sit_shaped', 0, 30),
    ('node_b_chair_variant_neutral_1', 5, 30),
    ('squat_neutral', 5, 0),
    ('squat_shaped', 10, 30),
    ('table_bilateral_palms_neutral', 10, 0),
    ('task4_table_structured-022', 0, 30),
)
SEED = 1103
ITERATIONS = 28
PILOT_SECONDS = 900
SPLIT_SECONDS = 120
COST_EPS = 1e-9
SCORER_COMMIT = 'ca7593c9739627af6477a94fe8b3cbb734b08e7b'
LOCK_SHA = 'f24a4cf69f7a71c8629d5ed2690650bf86a492d2cbd34d5613cc58be6dfdd220'
CHAIR_PLAN_SHA = '2f6df0970517bd74fb9b2dff42a00cfb7302e4e79a8097adec1f3616b4bcbedb'
CHAIR_SUMMARY_SHA = '6954dc4f10bb4ed128171990d5ab8dcc47f41a0b01852bdbc3a3a98e561fbd20'
CHAIR_REPLAY_LOCK_SHA = 'f45aefbd156ca74ca753346647e730ba11b8d219ef4079fa6f4393d575a82c73'
CORPUS_SHA = '171dfbf488963da3dd6a94662a358c540068d054340bfef6eaa51ecc94ca9b31'
PRESET_SHA = 'ddb2d530ffb4a702f868967806058cc41f685be01316bd676f8fe9041cd2099a'


@dataclass
class Case:
    id: str
    family: str
    q: np.ndarray
    t: np.ndarray
    reference: tuple
    body: object
    verifier: object
    cad: object
    contacts: list
    observations: list
    axes: np.ndarray
    readings: list
    source: dict
    archived_terminal: tuple | None = None
    archived_first_step: tuple | None = None

    def local(self):
        from .solver import _ledger
        from .solver_core import LocalModel, sample_atlas

        return LocalModel(self.body, self.cad, sample_atlas(self.body), deepcopy(self.contacts),
                          deepcopy(self.observations), self.axes.copy(), self.q, self.t, _ledger(),
                          thigh_atlas=self.verifier.thigh_atlas)


def _sha(path):
    with path.open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()


def _bound(path, expected):
    path = Path(path).resolve(strict=True)
    if _sha(path) != expected:
        raise ValueError(f'Frozen input SHA-256 mismatch: {path}')
    return path


def _read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def _json_default(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f'Cannot serialize {type(value).__name__}')


def _json(value):
    return json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False, default=_json_default) + '\n'


def _write(path, value):
    path.write_text(_json(value), encoding='utf-8')


def _pose_sha(q, t):
    return sha256(np.asarray(q, dtype='<f4').tobytes() + np.asarray(t, dtype='<f4').tobytes()).hexdigest()


def perturb(q, t, case_id, degrees, root_mm):
    from scipy.spatial.transform import Rotation

    key = sha256(f'{SEED}:{case_id}'.encode()).digest()
    rng = np.random.default_rng(int.from_bytes(key[:8], 'little'))
    axes = rng.normal(size=(21, 3))
    axes[[3, 4], 1:] = 0.  # Only flexion for knees. Index zero corresponds to joint 1.
    axes /= np.sqrt(np.mean(np.sum(axes**2, axis=1)))
    direction = rng.normal(size=3)
    direction /= np.linalg.norm(direction)
    moved = q.copy()
    if degrees:
        moved[1:22] = (Rotation.from_rotvec(q[1:22]) *
                       Rotation.from_rotvec(np.deg2rad(degrees)*axes)).as_rotvec()
    return moved, (t + direction*(root_mm/1000)).astype(np.float32)


def _load_scorer():
    folder = STAGE1 / 'intent'
    path = _bound(folder / 'INTENT_AND_GATE_LOCK.json', LOCK_SHA)
    receipt = _read(path)
    if receipt['code_commit'] != SCORER_COMMIT or (folder / 'INTENT_AND_GATE_LOCK.sha256').read_text().strip() != LOCK_SHA:
        raise ValueError('Stage-one scorer lock identity mismatch')
    source = _bound(folder / 'locked-scoring-source' / 'p4_intent.py', receipt['source_sha256']['p4_intent.py'])
    spec = importlib.util.spec_from_file_location('interaction_generation._p4_frozen_intent', source)
    # The scorer imports package-relative evaluation helpers. Compile the locked bytes without a .pyc write.
    scorer = importlib.util.module_from_spec(spec)
    exec(compile(source.read_bytes(), str(source), 'exec'), scorer.__dict__)
    return scorer, dict(commit=SCORER_COMMIT, lock_sha256=LOCK_SHA, source_sha256=_sha(source))


def _decode(body, q, t):
    import torch

    with torch.inference_mode():
        return tuple(x.numpy() for x in body(torch.tensor(q, dtype=torch.float32),
                                             torch.tensor(t, dtype=torch.float32)))


def _intent_readings(scorer, case_id, contacts, joints):
    def clause(kind, part, value, surface=None):
        # Synthetic references define the 3D labels. View identifiers are schema provenance, not detector outputs.
        return dict(kind=kind, part=part, surface=surface, value=value, state='visible', required=True,
                    views=['01_main', '02_aux', '03_aux'])

    readings = []
    for edge in contacts:
        part = 'back' if edge['body_part'] == 'upper_torso' else edge['body_part']
        role = edge['role']
        kind = 'support' if role == 'support' else 'contact'
        readings.append(clause(kind, part, 'bearing' if role == 'support' else role, edge['surface']))
    for part, value in scorer.direction_features(joints).items():
        if value is not None:
            readings.append(clause('direction', part, value))
    return scorer.validate_readings([dict(id=case_id, clauses=readings)])


def load_cases(model_override=None):
    from .acceptance import StaticVerifier
    from .body import ShapeBodyModel, load_shape_pose
    from .geometry import OriginalMesh
    from .node_b import read_triangular_obj
    from .surface_parser import bind_surface_regions

    scorer, scorer_lock = _load_scorer()
    gn = CHAIR_ARCHIVE / 'diagnostics' / 'gn-replay'
    chair_plan = _read(_bound(CHAIR_ARCHIVE / 'protocol.lock.json', CHAIR_PLAN_SHA))
    gn_summary = _read(_bound(gn / 'summary.json', CHAIR_SUMMARY_SHA))
    replay = _read(_bound(gn / 'replay.lock.json', CHAIR_REPLAY_LOCK_SHA))
    corpus = _read(_bound(CORPUS, CORPUS_SHA))
    model = _bound(model_override or chair_plan['model'], chair_plan['model_sha256'])
    if _sha(model) != corpus['model_sha256']:
        raise ValueError('The chair and EXP2 archives must share the licensed template')

    cases = []
    jobs = {r['job']['cad_id']: r for r in chair_plan['jobs']}
    observations = {r['cad_id']: r for r in gn_summary['chairs']}
    baseline_options = dict(allow_joint_folds=True, allow_intrinsic_toes=True, allow_thigh_contacts=True)
    if chair_plan['solver_config'] != dict(allow_thigh_touch=True, fast_acceptance=True,
                                            max_iterations=ITERATIONS, max_solutions=1):
        raise ValueError('Unexpected archived chair GN budget')
    for key in CHAIRS:
        job, gn_row = jobs[key], observations[key]
        cad_path = _bound(job['job']['path'], job['job']['cad_sha256'])
        parsed_path = _bound(job['surfaces'], replay['inputs_sha256'][job['surfaces']])
        cad, _ = bind_surface_regions(*read_triangular_obj(cad_path), _read(parsed_path))
        graph = _bound(gn / key / 'bound-contacts.json', gn_row['contact_sha256'])
        pose = _bound(gn / key / 'pre-GN.npz', gn_row['stages']['pre-GN']['pose_sha256'])
        post = _bound(gn / key / 'post-GN.npz', gn_row['stages']['post-GN']['pose_sha256'])
        q, t, betas = load_shape_pose(pose)
        np.testing.assert_array_equal(betas, np.asarray(job['job']['betas'], dtype=np.float32))
        body = ShapeBodyModel(model, betas)
        contacts = _read(graph)
        _, joints = _decode(body, q, t)
        preset = None
        if key == CHAIRS[1]:
            path = _bound(STAGE1 / 'gn-audit-verified' / key / 'iterates.npz', PRESET_SHA)
            with np.load(path, allow_pickle=False) as arrays:
                np.testing.assert_array_equal(arrays['q00'], q)
                np.testing.assert_array_equal(arrays['t00'], t)
                preset = arrays['q01'], arrays['t01']
        source = dict(slot=gn_row['original_start_id'], cad=cad_path, cad_sha256=_sha(cad_path),
                      cad_geometry_sha256=cad.sha256, surfaces=parsed_path, surfaces_sha256=_sha(parsed_path),
                      reference_pose=pose, reference_sha256=_sha(pose), contacts=contacts,
                      contacts_sha256=_sha(graph), verifier_options=baseline_options)
        cases.append(Case(key, 'chair_witness', q, t, (q, t), body, StaticVerifier(body, **baseline_options),
                          cad, contacts, gn_row['pose_observations'], np.asarray(gn_row['view_axes']),
                          _intent_readings(scorer, key, contacts, joints), source, load_shape_pose(post)[:2], preset))

    references = {r['id']: r for r in corpus['cases']}
    for key, degrees, root_mm in PROBES:
        row = references[key]
        pose = _bound(row['reference_pose'], row['reference_sha256'])
        cad_path = _bound(row['cad_obj'], row['cad_sha256'])
        cq, ct, betas = load_shape_pose(pose)
        np.testing.assert_array_equal(betas, np.asarray(row['betas'], dtype=np.float32))
        q, t = perturb(cq, ct, key, degrees, root_mm)
        cad = OriginalMesh(*read_triangular_obj(cad_path), row['regions'])
        if cad.sha256 != row['cad_array_sha256']:
            raise ValueError(f'Original CAD arrays changed for {key}')
        body = ShapeBodyModel(model, betas)
        _, joints = _decode(body, cq, ct)
        contacts = row['contacts']
        options = row['verifier_options']
        source = dict(cad=cad_path, cad_sha256=row['cad_sha256'], cad_geometry_sha256=cad.sha256,
                      reference_pose=pose, reference_sha256=row['reference_sha256'], contacts=contacts,
                      verifier_options=options, perturbation=dict(local_rms_deg=degrees, root_mm=root_mm, seed=SEED))
        cases.append(Case(key, row['family'], q, t, (cq, ct), body, StaticVerifier(body, **options), cad, contacts,
                          [], np.array([[1., 0., 0.], [0., 0., -1.]]),
                          _intent_readings(scorer, key, contacts, joints), source))
    lock = dict(scorer=scorer_lock, model=model, model_sha256=_sha(model), corpus_sha256=CORPUS_SHA,
                chair_plan_sha256=CHAIR_PLAN_SHA, chair_gn_summary_sha256=CHAIR_SUMMARY_SHA,
                chair_replay_lock_sha256=CHAIR_REPLAY_LOCK_SHA, preset_trajectory_sha256=PRESET_SHA,
                iterations_each=ITERATIONS, starts_each=1, pilot_seconds=PILOT_SECONDS, split_seconds=SPLIT_SECONDS,
                engine_sha256={p.name: _sha(p) for p in (Path(__file__), *[Path(__file__).with_name(name) for name in
                               ('p4_joint_search.py', 'p4_nearfield.py', 'p4_support.py', 'p4_protection.py',
                                'solver.py', 'solver_core.py', 'acceptance.py', 'geometry.py')]) if p.is_file()},
                cases=[dict(id=c.id, family=c.family, q=c.q, t=c.t, betas=c.body.betas.numpy(),
                            pose_sha256=_pose_sha(c.q, c.t), view_axes=c.axes, observations=c.observations,
                            evaluation_only_readings=c.readings, **c.source) for c in cases])
    return cases, scorer, lock


def _physical_metrics(proof):
    cad = proof['cad']
    return dict(checks=proof['checks'], cad_pairs=cad['surface_pair_count'],
                inside_body=cad['inside_body_vertices'], inside_cad=cad['inside_cad_vertices'],
                blocking_self=proof['self_intersection']['new_pair_count'], ground_min_mm=proof['ground_min_mm'])


def _evidence(scorer, case, q, t, proof):
    load_keys = proof['support'].get('normal_load_fractions', {})
    # The EXP2 receipts predate the scorer's canonical name for the back. Alias only inside the scoring adapter.
    proof = dict(proof, contacts=[dict(edge, body_part='back') if edge['body_part'] == 'upper_torso' else edge
                                  for edge in proof['contacts']],
                 support=dict(proof['support'], normal_load_fractions={k.replace(':upper_torso', ':back'): v
                                                                      for k, v in load_keys.items()}))
    result = scorer.pose_evidence(case.body, q, t, case.cad, proof, case.readings)
    return scorer.score_intent(case.readings, result)


def select_arms(candidates, unprotected, protected):
    selected = {}
    for name, enabled in ((unprotected, False), (protected, True)):
        result = protect(candidates, protection=enabled)
        index = next(i for i, entry in enumerate(candidates) if entry is result.candidate)
        selected[name] = dict(selected_step=index, terminal_step=len(candidates)-1, reason=result.reason,
                              physical=result.candidate.physical, intent=result.candidate.intent,
                              complete=result.candidate.complete)
    return selected


def _worsened(prev, current):
    a, b = _physical_metrics(prev), _physical_metrics(current)
    flags = [key for key, status in a['checks'].items() if status == 'pass' and b['checks'][key] != 'pass']
    for key in ('cad_pairs', 'inside_body', 'inside_cad', 'blocking_self'):
        if a[key] is not None and b[key] is not None and b[key] > a[key]:
            flags.append(key)
    if set(map(tuple, current['self_intersection']['new_pairs'])) - set(map(tuple, prev['self_intersection']['new_pairs'])):
        flags.append('new_self_faces')
    if b['ground_min_mm'] < -0.0001 and b['ground_min_mm'] < a['ground_min_mm']-.125:
        flags.append('ground_penetration')
    return flags


def _common_costs(model, states):
    """Score both arms on the original GN objective under shared fixed per-step correspondences."""
    i, j = model.rotation_ids.T
    xs = [np.r_[q[i, j].astype(float)-model.q[i, j], t.astype(float)-model.t] for q, t in states]
    reports = []
    for before, after in zip(xs, xs[1:]):
        x = np.stack((before, after))
        decoded = model.decode(x)
        correspondence = model.correspondence(decoded[2][0])
        fixed = model.residual(x, correspondence, decoded)
        refreshed = model.residual(x[1:], model.correspondence(decoded[2][1]))[0]
        costs = np.sum(fixed**2, axis=1)
        reports.append(dict(cost_before=costs[0], cost_after_fixed=costs[1],
                            cost_after_refreshed=float(refreshed@refreshed)))
    return reports


def _baseline(local):
    from .p4_gn_audit import capture_refine
    from .solver import SolverConfig, _refine

    cfg = SolverConfig(max_starts=1, max_iterations=ITERATIONS, fast_acceptance=True,
                       allow_thigh_touch=local.thigh_atlas is not None)
    result, accepted = capture_refine(_refine, local, cfg)
    poses = [tuple(x[0].astype(np.float32) for x in local.unpack(row[1][None, :])) for row in accepted]
    if _pose_sha(*poses[-1]) != _pose_sha(*result[:2]):
        raise RuntimeError('Instrumented baseline terminal differs from unchanged _refine output')
    return poses, dict(local.ledger, events=result[4])


def _check_time(deadline):
    if perf_counter() >= deadline:
        raise TimeoutError('Pilot budget expired')


def run_path(case, scorer, joint, deadline, *, enabled_support=True, max_iterations=ITERATIONS, certificate_cache=None):
    _check_time(deadline)
    start = perf_counter()
    local = case.local()
    if joint:
        from .p4_joint_search import run_joint

        states, ledger = run_joint(local, case.verifier, case.q.copy(), case.t.copy(),
                                   enabled_support=enabled_support, max_iterations=max_iterations, deadline=deadline)
    else:
        states, ledger = _baseline(local)
    search_s = perf_counter()-start
    if ledger.get('timed_out') or perf_counter() >= deadline:
        raise TimeoutError(f'{case.id} search exceeded its deadline')
    states = [(np.asarray(q, dtype=np.float32), np.asarray(t, dtype=np.float32)) for q, t in states]
    if not states or _pose_sha(*states[0]) != _pose_sha(case.q, case.t):
        raise RuntimeError(f'{case.id} search failed to preserve the paired starting state in its trace')
    if not joint and case.archived_terminal and _pose_sha(*states[-1]) != _pose_sha(*case.archived_terminal):
        raise RuntimeError(f'{case.id} old GN terminal differs from the archived replay')

    cost_start = perf_counter()
    common = _common_costs(case.local(), states)
    objective_audit_s = perf_counter()-cost_start
    records, candidates = [], []
    exact_s = score_s = 0.
    cache = {} if certificate_cache is None else certificate_cache
    for step, (q, t) in enumerate(states):
        _check_time(deadline)
        stamp = _pose_sha(q, t)
        proof, intent, cert_s, intent_s = cache.get(stamp, (None, None, 0., 0.))
        if proof is None:
            tick = perf_counter()
            proof = case.verifier.evaluate(q, t, case.cad, case.contacts)
            cert_s = perf_counter()-tick
            tick = perf_counter()
            intent = _evidence(scorer, case, q, t, proof)
            intent_s = perf_counter()-tick
            cache[stamp] = proof, intent, cert_s, intent_s
            exact_s += cert_s
            score_s += intent_s
        candidate = CertifiedCandidate.from_report(q, t, proof, intent=intent['intent'])
        candidates.append(candidate)
        records.append(dict(step=step, pose_sha256=stamp, q=q, t=t, physical=candidate.physical,
                            intent=intent, exact_s=cert_s, score_s=intent_s, metrics=_physical_metrics(proof),
                            worsening=_worsened(cache[records[-1]['pose_sha256']][0], proof) if step else [],
                            objective=common[step-1] if step else None))
    # Keep the full original proof for the selected/terminal poses and compact measured data for all iterates.
    arm_pair = ('J', 'PJ') if joint else ('B0', 'P')
    arms = select_arms(candidates, *arm_pair)
    proofs = {records[a['selected_step']]['pose_sha256'] for a in arms.values()}
    proofs.add(records[0]['pose_sha256'])
    common_down = [r for r in records[1:] if r['objective']['cost_after_refreshed'] <
                   r['objective']['cost_before']-COST_EPS]
    any_down_but_worse = sum(bool(r['worsening']) for r in common_down)
    return dict(arms=arms, accepted_steps=len(records)-1, search_s=search_s, exact_s=exact_s, scorer_s=score_s,
                objective_audit_s=objective_audit_s, wall_s=perf_counter()-start, ledger=ledger, steps=records,
                exact_proofs={stamp: cache[stamp][0] for stamp in sorted(proofs)},
                decreasing_steps=len(common_down), decreasing_but_worse=any_down_but_worse,
                support=support_stats(ledger) if joint else None,
                same_pose_as_input=records[0]['pose_sha256'] == records[-1]['pose_sha256'])


def needs_support_split(ledger):
    checked = ledger.get('support_checks', 0)
    return checked >= 5 and ledger.get('support_rejected', 0)/checked >= .30


def support_stats(ledger):
    trials = ledger.get('trial_steps', len(ledger.get('events', ())))
    checked, rejected = (ledger.get(k, 0) for k in ('support_checks', 'support_rejected'))
    if not 0 <= rejected <= checked <= trials:
        raise ValueError('Support rejection, LP and trial counters are inconsistent')
    return dict(trials=trials, lp_checks=checked, rejected=rejected, admitted=checked-rejected,
                fraction_of_all_trials=rejected/trials if trials else None,
                fraction_of_lp_checks=rejected/checked if checked else None)


def forecast(baseline_s, joint_s, baseline_bytes, joint_bytes):
    total = 88+600+1536
    runs = total//4  # All stage-three blocks balance the four protection × joint combinations.
    return dict(retention=88, recovery=600, chairs=1536, total_budget_units=total,
                independent_searches=2*runs, replaying_each_arm_serial_s=2*runs*(baseline_s+joint_s),
                sharing_protection_pairs_serial_s=runs*(baseline_s+joint_s),
                compact_receipts_estimated_bytes=int(runs*(baseline_bytes+joint_bytes)))


def _preset_support(case):
    from .p4_support import SupportGate, measure

    before = measure(*_decode(case.body, case.q, case.t), case.cad, case.contacts)
    after = measure(*_decode(case.body, *case.archived_first_step), case.cad, case.contacts)
    gate = SupportGate()
    gate.record(before)
    return dict(before_feasible=bool(before.feasible), before_mm=before.mm,
                trial_feasible=bool(after.feasible), trial_mm=after.mm, rejected=not gate.accepts(after))


def _peak_memory_bytes():
    if os.name != 'nt':
        import resource

        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return peak if sys.platform == 'darwin' else peak*1024
    import ctypes
    from ctypes import wintypes

    class Counters(ctypes.Structure):
        _fields_ = [('cb', wintypes.DWORD), ('PageFaultCount', wintypes.DWORD)] + [
            (name, ctypes.c_size_t) for name in ('PeakWorkingSetSize', 'WorkingSetSize', 'QuotaPeakPagedPoolUsage',
                                                'QuotaPagedPoolUsage', 'QuotaPeakNonPagedPoolUsage',
                                                'QuotaNonPagedPoolUsage', 'PagefileUsage', 'PeakPagefileUsage')]

    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    psapi = ctypes.WinDLL('psapi', use_last_error=True)
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    psapi.GetProcessMemoryInfo.argtypes = (wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD)
    usage = Counters()
    usage.cb = ctypes.sizeof(usage)
    if not psapi.GetProcessMemoryInfo(kernel.GetCurrentProcess(), ctypes.byref(usage), usage.cb):
        raise ctypes.WinError(ctypes.get_last_error())
    return usage.PeakWorkingSetSize


def _stats(rows, field):
    values = [r[field] for r in rows]
    return dict(total=float(sum(values)), p50=float(np.percentile(values, 50)),
                p90=float(np.percentile(values, 90))) if values else None


def summarize(rows, preset, elapsed_s, split):
    counts = Counter()
    arm_outcomes = {arm: Counter() for arm in ('B0', 'P', 'J', 'PJ')}
    gains, losses = [], []
    for row in rows:
        for path in ('baseline', 'joint'):
            for arm, outcome in row[path]['arms'].items():
                arm_outcomes[arm].update(k for k in ('physical', 'intent', 'complete') if outcome[k])
        if row['family'] != 'chair_witness':
            old, new = row['baseline']['arms']['B0']['physical'], row['joint']['arms']['J']['physical']
            counts['initially_failed'] += not row['joint']['steps'][0]['physical']
            if old and not new:
                losses.append(row['id'])
            if new and not old and not row['joint']['steps'][0]['physical']:
                gains.append(row['id'])
    chairs = [row for row in rows if row['family'] == 'chair_witness']
    direct_chairs = sum(row['joint']['arms']['J']['complete'] and
                        all(r['metrics']['checks']['support'] == 'pass' and r['metrics']['blocking_self'] == 0
                            for r in row['joint']['steps']) for row in chairs)
    effective_support = sum(r['joint']['support']['admitted'] for r in rows)
    timing, rates = {}, {}
    probes = [row for row in rows if row['family'] != 'chair_witness']
    for path in ('baseline', 'joint'):
        trajectories = [r[path] for r in rows]
        timing[path] = {field: _stats(trajectories, field) for field in
                        ('search_s', 'exact_s', 'scorer_s', 'objective_audit_s', 'wall_s')}
        timing[path].update({field: _stats([r['ledger'] for r in trajectories if field in r['ledger']], field)
                             for field in ('nearfield_s', 'support_s')})
        measured = [r[path] for r in probes]
        down = sum(r['decreasing_steps'] for r in measured)
        worse = sum(r['decreasing_but_worse'] for r in measured)
        rates[path] = dict(decreasing_steps=down, decreasing_but_worse=worse, rate=worse/down if down else None)
    old, new = (rates[p]['rate'] for p in ('baseline', 'joint'))
    stage3 = None
    if rows:
        # One terminal audit per result; extra protection and per-iterate trace overhead are reported separately.
        stage3 = forecast(*[float(np.median([r[p]['search_s']+r[p]['steps'][-1]['exact_s']+
                                            r[p]['steps'][-1]['score_s'] for r in rows]))
                            for p in ('baseline', 'joint')],
                         *[float(np.mean([len(_json(dict(arms=r[p]['arms'], terminal=r[p]['steps'][-1])).encode())
                                          for r in rows])) for p in ('baseline', 'joint')])
        stage3['full_pilot_trace_serial_s'] = 556*sum(timing[p]['wall_s']['p50'] for p in ('baseline', 'joint'))
        stage3['full_pilot_trace_estimated_bytes'] = int(556*sum(
            np.mean([len(_json(r[p]).encode()) for r in rows]) for p in ('baseline', 'joint')))
    support = support_stats({ledger_key: sum(r['joint']['support'][key] for r in rows)
                             for ledger_key, key in (('trial_steps', 'trials'), ('support_checks', 'lp_checks'),
                                                     ('support_rejected', 'rejected'))})
    quality_gates = dict(chairs_direct=direct_chairs == 2, recovery=bool(gains) and not losses,
                         less_worsening=old is not None and new is not None and new < old,
                         support=bool(preset and preset['before_feasible'] and not preset['trial_feasible'] and
                                      preset['rejected'] and effective_support > 0),
                         runtime=len(rows) == 8 and elapsed_s <= PILOT_SECONDS,
                         split_resolved=not split['triggered'] or split['state'] == 'completed')
    return dict(cases_completed=len(rows), arm_outcomes=arm_outcomes, raw_failed_probes=counts['initially_failed'],
                recovered=gains, lost=losses, decreasing_step_worsening=rates, pilot_wall_s=elapsed_s,
                preset_support=preset, support=support,
                nearfield_backtracks=sum(r['joint']['ledger'].get('nearfield_backtracks', 0) for r in rows),
                fixed_rejected=sum(r['joint']['ledger'].get('fixed_rejected', 0) for r in rows),
                peak_rss_bytes=_peak_memory_bytes(), timing_s=timing, stage3_forecast=stage3,
                split=split, pilot_gates=quality_gates, regression_gate='pending_external_replays',
                recommendation='GO_PENDING_REGRESSIONS' if all(quality_gates.values()) else 'NO_GO')


def _render_report(rows, stats):
    def fraction(value):
        return '—' if value is None else f'{value:.1%}'

    lines = ['# P4 阶段 2 固定先导', '', f"**{stats['recommendation']}**", '',
             'B0 和 P 共用旧 GN 搜索。J 和 PJ 共用阶段内联合搜索。P、PJ 在输出时启用候选保护。',
             '表内每格依次为物理、冻结意图、两者同时通过。每条轨迹的初姿和终态均独立验收。', '',
             '| 样本 | 初姿物理 | B0 | P | J | PJ | 支撑拒步／全试步／LP／放行 | 拒率全试步／LP | 近场回缩 |',
             '|---|---|---|---|---|---|---:|---:|---:|']
    for row in rows:
        arms = {**row['baseline']['arms'], **row['joint']['arms']}
        flags = lambda arm: '/'.join('✓' if arms[arm][key] else '×' for key in ('physical', 'intent', 'complete'))
        ledger = row['joint']['ledger']
        support = row['joint']['support']
        raw = '✓' if row['joint']['steps'][0]['physical'] else '×'
        cells = ' | '.join(flags(a) for a in ('B0', 'P', 'J', 'PJ'))
        lines.append(f"| {row['id']} | {raw} | {cells} | {support['rejected']}/{support['trials']}/"
                     f"{support['lp_checks']}/{support['admitted']} | {fraction(support['fraction_of_all_trials'])}/"
                     f"{fraction(support['fraction_of_lp_checks'])} | {ledger.get('nearfield_backtracks', 0)} |")
    lines += ['', '## 门禁与预算', '']
    lines.extend(f"- `{key}` {'通过' if passed else '待复核'}" for key, passed in stats['pilot_gates'].items())
    lines.extend(['', f"- 净新增恢复 {stats['recovered']}，原通过丢失 {stats['lost']}。",
                  f"- 先导墙时 {stats['pilot_wall_s']:.2f} 秒，峰值常驻内存 {stats['peak_rss_bytes']/2**20:.1f} MiB。",
                  '- 全量单测、SPEC、Node B 22/22、Refiner v2 11 数组由独立回归记录判定。',
                  '- 阶段 3 外推为串行估算。终态验收版与保留先导全轨迹版分别计费。实际椅子批量运行会受起点拒绝和缓存影响。',
                  '- `summary.json` 保存耗时 P50/P90、阶段 3 墙时与磁盘估算、拆分归因及支撑硬门反例。',
                  '- `cases/` 保存逐步原网格结果、目标函数共同口径核查、各臂所选姿态、正式证书和求解器本身的事件日志。',
                  '- `input-lock.json` 记录正式比较前锁定的源姿态、目标体型、扰动、接触图、评分输入与代码哈希。'])
    split = stats['split']
    if split['triggered']:
        lines.append(f"- 支撑拆分 `{split['state']}`。完成 {len(split['completed_pairs'])}/{len(split['selected_cases'])} "
                     f"组配对，{len(split['comparison'])}/{2*len(split['selected_cases'])} 臂，"
                     f"墙时 {split['wall_s']:.2f} 秒，预留预算 {SPLIT_SECONDS} 秒。")
    return '\n'.join(lines) + '\n'


def _run_split(cases, rows, scorer, deadline, remaining):
    by_id = {r['id']: r for r in rows}
    reasons = {}
    for row in rows:
        ledger = row['joint']['ledger']
        rejected = ledger.get('support_rejected', 0)
        if needs_support_split(ledger) or (rejected and (row['joint']['accepted_steps'] == 0 or
               (row['baseline']['arms']['B0']['physical'] and not row['joint']['arms']['J']['physical']))):
            reasons[row['id']] = 'support_rejections_or_lost_recovery'
    if len(rows) < len(cases):
        reasons['pilot'] = 'main_budget_exhausted'
    if not reasons:
        return dict(triggered=False, state='not_applicable', reasons={}, comparison=[])

    started = perf_counter()
    deadline = min(deadline, started+SPLIT_SECONDS)
    selected = list(dict.fromkeys([CHAIRS[1], *[c.id for c in cases if c.id in reasons], *remaining]))[:2]
    entries = []
    status = 'completed'
    for key in selected:
        case = next(c for c in cases if c.id == key)
        cache = {}
        try:
            for support in (False, True):
                path = run_path(case, scorer, True, deadline, enabled_support=support, max_iterations=4,
                                certificate_cache=cache)
                entries.append(dict(id=key, enabled_support=support, paired_full_pilot=key in by_id, **path))
        except TimeoutError:
            status = 'incomplete_budget'
            break
    completed = [key for key in selected if sum(row['id'] == key for row in entries) == 2]
    return dict(triggered=True, state=status, reasons=reasons, comparison=entries, iterations_each=4,
                selected_cases=selected, completed_pairs=completed, wall_s=perf_counter()-started,
                budget_s=max(0., deadline-started))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, help='Alternate local path to the same SHA-256 licensed template')
    parser.add_argument('--output', type=Path, help='New p4-stage2-pilot-* directory under outputs/local_audit')
    parser.add_argument('--check-inputs', action='store_true', help='Read-only preflight without search or report writes')
    args = parser.parse_args(argv)
    for var in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'IGL_NUM_THREADS'):
        os.environ[var] = '1'
    import torch

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    clock = perf_counter()
    cases, scorer, lock = load_cases(args.model)
    lock['command'] = list2cmdline([sys.executable, '-B', '-m',
                         'interaction_generation.p4_stage2_pilot', *(sys.argv[1:] if argv is None else argv)])
    if args.check_inputs:
        print(_json(lock), end='')
        return 0
    from .p4_joint_search import run_joint  # Confirm search API exists before reserving the output directory.

    if not callable(run_joint):
        raise TypeError('The P4 joint solver is not callable')
    timestamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    output = (args.output or AUDIT / f'p4-stage2-pilot-{timestamp}').resolve()
    if output.parent != AUDIT.resolve() or not output.name.startswith('p4-stage2-pilot-'):
        parser.error('Use a new direct child of outputs/local_audit named p4-stage2-pilot-*')
    output.mkdir(exist_ok=False)
    _write(output / 'input-lock.json', lock)
    (output / 'cases').mkdir()
    preset = _preset_support(cases[1])
    rows = []
    interrupted = None
    for case in cases:
        cache = {}
        baseline = None
        try:
            baseline = run_path(case, scorer, False, clock+PILOT_SECONDS-SPLIT_SECONDS, certificate_cache=cache)
            joint = run_path(case, scorer, True, clock+PILOT_SECONDS-SPLIT_SECONDS, certificate_cache=cache)
        except TimeoutError as exc:
            interrupted = str(exc)
            if baseline is not None:
                _write(output / 'cases' / f'{case.id}.partial.json', dict(id=case.id, baseline=baseline,
                                                                         interrupted=interrupted))
            break
        row = dict(id=case.id, family=case.family, baseline=baseline, joint=joint)
        _write(output / 'cases' / f'{case.id}.json', row)
        rows.append(row)
        print(case.id, {name: outcome['reason'] for path in (baseline, joint)
                        for name, outcome in path['arms'].items()}, flush=True)
    split = _run_split(cases, rows, scorer, clock+PILOT_SECONDS, [c.id for c in cases[len(rows):]])
    if split['comparison']:
        _write(output / 'support-split.json', split)
        split = dict(split, comparison=[{k: r[k] for k in ('id', 'enabled_support', 'arms', 'search_s', 'wall_s')}
                                        for r in split['comparison']])
    stats = summarize(rows, preset, perf_counter()-clock, split)
    stats['interrupted'] = interrupted
    _write(output / 'summary.json', stats)
    (output / 'REPORT.md').write_text(_render_report(rows, stats), encoding='utf-8')
    print(output / 'REPORT.md', stats['recommendation'], flush=True)
    return int(stats['recommendation'] == 'NO_GO')


if __name__ == '__main__':
    raise SystemExit(main())
