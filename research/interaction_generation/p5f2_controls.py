"""Paired P4 protection and prelocked, single-start P5E ladder."""

from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, fields
from pathlib import Path
import subprocess
from time import perf_counter
from types import ModuleType

import numpy as np

from .acceptance import StaticVerifier
from .body import load_shape_pose
from .boundary_funnel import analyze, decode
from .dual_track_evaluator import evaluate
from .p4_escape import cad_violation, self_violation
from .p4_joint_search import run_joint
from .p4_stage2_pilot import ITERATIONS as P4_ITERATIONS
from .p4_stage2_pilot import _evidence, _load_scorer, _pose_sha, _read, _sha, _write, load_cases
from .p4_stage21_pilot import configure_threads
from .p5c_batch_yield import CASE_SECONDS, ITERATIONS, OPTIONS, load_inputs
from .p5c_proposals import macro_check
from .p5e_probe import cases
from .p5f_diagnostic import P5E
from .p5f_geometry import contact_deficit
from .p5f_search import ResearchOptions
from .solver import _ledger
from .solver_core import LocalModel, sample_atlas


FLAG_NAMES = tuple(f.name for f in fields(ResearchOptions))
LADDER = tuple(ResearchOptions(**{name:True for name in FLAG_NAMES[:i]}) for i in range(len(FLAG_NAMES)+1))
NAMES = ('Base',*(name.removeprefix('p5f_') for name in FLAG_NAMES))
BASE = 'ced7010'
ENGINE_FILES = ('p4_joint_search.py','p5f_search.py','p4_escape.py','p4_nearfield.py','p4_support.py',
                'p5d_exact_search.py','solver_core.py','acceptance.py','geometry.py','boundary_funnel.py')
_RUNTIME = {}


def recovery_class(initial, steps, final):
    if initial=='pass' and not steps and final=='pass':
        return 'direct'
    if initial=='fail' and steps>0 and final=='pass':
        return 'recovered'
    return 'other_pass' if final=='pass' else 'failed'


def engine_hashes():
    return {name:_sha(Path(__file__).with_name(name)) for name in ENGINE_FILES}


def _original():
    path = 'research/interaction_generation/p4_joint_search.py'
    src = subprocess.check_output(['git','show',f'{BASE}:{path}'])
    module = ModuleType('interaction_generation._p5f_original_joint')
    exec(compile(src, f'{BASE}:{path}', 'exec'), module.__dict__)
    return module.run_joint


def _initialize():
    configure_threads()
    p4, scorer, p4lock = load_cases()
    model, metadata, _ = load_inputs()
    _RUNTIME.update(p4={c.id:c for c in p4}, scorer=scorer, p4lock=p4lock,
                    model=model, metadata=metadata, frozen=_original())


def _semantic_proof(proof):
    return {k:v for k,v in proof.items() if k!='timing_s'}


def _p4(ident):
    case = _RUNTIME['p4'][ident]
    scorer = _RUNTIME['scorer']
    initial = case.verifier.evaluate(case.q,case.t,case.cad,case.contacts)
    results = []
    terminal_poses = []
    for i, options in enumerate((None,*LADDER)):
        # Run the original P4 protection path with its locked iteration budget.
        execute = _RUNTIME['frozen'] if options is None else run_joint
        config = {} if options is None else {'research':options}
        states, log = execute(case.local(),case.verifier,case.q,case.t,
                              max_iterations=P4_ITERATIONS,initial_certificate=initial,optimized=True,**config)
        q,t = states[-1]
        proof = initial if len(states)==1 else case.verifier.evaluate(q,t,case.cad,case.contacts)
        intent = _evidence(scorer,case,q,t,proof)
        row = dict(initial=initial['status'], strict=proof['status'], intent=intent['intent'],
                   steps=len(states)-1, pose_sha256=[_pose_sha(*s) for s in states],
                   decisions=log['events'], proof=_semantic_proof(proof), checks=proof['checks'])
        results.append(row)
        terminal_poses.append(states)
        if i==1:
            exact = (results[0]==row and len(terminal_poses[0])==len(states) and all(
                     a[0].tobytes()==b[0].tobytes() and a[1].tobytes()==b[1].tobytes()
                     for a,b in zip(terminal_poses[0],states,strict=True)))
    original = results[0]
    eligibility = [((original['strict']!='pass' or r['strict']=='pass') and
                    (not original['intent'] or r['intent']) and
                    (initial['status']!='pass' or (r['strict']=='pass' and not r['steps']))) for r in results[1:]]
    print(f'P4 {ident} OFF exact={exact} protected={eligibility}',flush=True)
    return dict(id=ident, family=case.family, exact=exact, guards=eligibility,
                frozen=original, ladder=dict(zip(NAMES,results[1:],strict=True)))


def _severity(verifier, cad, q, t, graph, proof):
    v, _ = decode(verifier.body,q,t)
    obstacle = cad_violation(v,verifier.body.faces,cad,proof['cad'])
    body = self_violation(v,verifier.body.faces,proof['self_intersection']['new_pairs'])
    contacts = [contact_deficit(v,cad,e) for e in graph if e['surface']=='ground' or e['surface'] in cad.regions]
    gaps = [r['missing_gap_mm'] for r in contacts]
    return dict(cad_depth_mm=1000*obstacle.depth, self_depth_mm=1000*body.depth,
                self_faces=proof['self_intersection']['new_pair_count'], cad_faces=proof['cad']['surface_pair_count'],
                contact_debt_mm=sum(gaps), contact_failed=sum(r['status']!='pass' for r in proof['contacts']),
                score=1000*(obstacle.depth+body.depth)+sum(gaps))


def _p5(identifier):
    case = next(c for c in cases(_RUNTIME['model'],_RUNTIME['metadata']) if c.id==identifier)
    archive = P5E/'cases'/identifier
    lock = _read(P5E/'input-lock.json')['cases'][identifier]
    q,t,betas = load_shape_pose(archive/'raw_start-start.npz')
    if _pose_sha(q,t)!=lock['poses']['raw_start']['sha256'] or not np.array_equal(betas,case.body.betas.numpy()):
        raise ValueError(f'P5E input mismatch for {identifier}')
    verifier = StaticVerifier(case.body,**OPTIONS)
    atlas = sample_atlas(case.body)
    decision = analyze(case.body,case.cad,*case.raw,case.graph,case.spec)
    if not decision.accepted or list(decision.contacts)!=lock['solved_graph']:
        raise ValueError(f'P5E contact graph changed for {identifier}')
    contacts = list(decision.contacts)
    obs = [dict(o,confidence=o.get('confidence',1.)*decision.posture_weight)
           if o['segment'] in {'torso','left_thigh','right_thigh'} else o for o in case.observations]
    initial = verifier.evaluate(q,t,case.cad,contacts)
    initial_depth = _severity(verifier,case.cad,q,t,contacts,initial)
    scorer = _RUNTIME['scorer']
    readings = case.score(scorer)
    output = {}
    for name,options in zip(NAMES,LADDER,strict=True):
        began = perf_counter()
        local = LocalModel(case.body,case.cad,atlas,contacts,obs,case.axes,q,t,_ledger(),thigh_atlas=verifier.thigh_atlas)
        states, ledger = run_joint(local,verifier,q,t,max_iterations=ITERATIONS,deadline=began+CASE_SECONDS,
                                  compensation_joints=decision.unlocked_joints,optimized=True,research=options)
        seconds = perf_counter()-began
        tail_q,tail_t = states[-1]
        checked = evaluate(verifier,tail_q,tail_t,case.cad,contacts,scorer=scorer,readings=readings,
                           decision=decision,spec=case.spec,anchor=case.raw)
        proof = checked['strict_certificate']
        macro = (macro_check(case.action,decode(case.body,tail_q,tail_t)[1])[0] if case.action else True)
        row = dict(initial_cert=initial['status'],final_cert=proof['status'],steps=len(states)-1,
                   outcome=recovery_class(initial['status'],len(states)-1,proof['status']),
                   a=bool(checked['track_a']['intent']['joint'] and macro),b=bool(checked['track_b']['intent']['joint'] and macro),
                   checks=proof['checks'], seconds=seconds,timed_out=ledger['timed_out'],
                   pose_sha256=_pose_sha(tail_q,tail_t), q=tail_q,t=tail_t,search=ledger,
                   **_severity(verifier,case.cad,tail_q,tail_t,contacts,proof))
        output[name] = row
        print(f'P5E {identifier}/{name}: {row["steps"]} steps A={row["a"]} B={row["b"]}',flush=True)
    base_match = output['Base']['pose_sha256']==_read(archive/'results.json')['arms']['raw_start']['final_sha256']
    return dict(id=identifier, source=case.source, betas=betas, start=initial_depth,
                input_sha256=_pose_sha(q,t), raw_base_exact=base_match, ladder=output)


def select(p4,p5):
    if not all(row['exact'] for row in p4) or not all(row['raw_base_exact'] for row in p5):
        raise ValueError('OFF trace did not match the frozen P4/P5E inputs')
    ranking = []
    for i,name in enumerate(NAMES):
        rows = [r['ladder'][name] for r in p5]
        metrics = (sum(r['outcome']=='recovered' for r in rows),sum(r['a'] for r in rows),sum(r['b'] for r in rows),
                   -sum(r['score'] for r in rows), -sum(not r['steps'] for r in rows), -i)
        ranking.append(dict(stage=name, eligible=all(r['guards'][i] for r in p4), score=metrics))
    winner = max((r for r in ranking if r['eligible']),key=lambda r:r['score'])['stage']
    return dict(selected=winner,options=asdict(LADDER[NAMES.index(winner)]),ranking=ranking)


def controls(output, workers):
    folder = output/'controls'
    folder.mkdir()
    p4scenes, _, p4lock = load_cases()
    p4_ids = [case.id for case in p4scenes]
    p5_lock = _read(P5E/'input-lock.json')
    p5_ids = list(p5_lock['cases'])
    engines = engine_hashes()
    _write(folder/'prelock.json',dict(p4=p4lock,p5e_lock_sha256=_sha(P5E/'input-lock.json'), p5e_cases=p5_ids,
           engines=engines,p4_runtime='P5D accelerated path on paired old/current source',
           p5e_arm='raw_start',p5e_budget=dict(starts=1,iterations=8,seconds=30),p4_iterations=P4_ITERATIONS,
           training=0,stage_flags={k:asdict(v) for k,v in zip(NAMES,LADDER,strict=True)},
           ranking=['P4 no regressions','P5E recovered','P5E A','P5E B','negative total continuous debt',
                    'negative zero-step count','fewer switches']))
    del p4scenes
    def phase(run,ids,count,label):
        receipts = {}
        target = folder/label
        target.mkdir()
        with ProcessPoolExecutor(count,initializer=_initialize) as pool:
            pending = {pool.submit(run,k):k for k in ids}
            for job in as_completed(pending):
                key = pending[job]
                record = job.result()
                _write(target/f'{key}.json',record)
                receipts[key] = record
        return [receipts[k] for k in ids]

    p4 = phase(_p4,p4_ids,workers,'p4-cases')
    _write(folder/'p4.json',p4)
    p5 = phase(_p5,p5_ids,min(workers,3),'p5e-cases')
    _write(folder/'p5e.json',p5)
    if engine_hashes()!=engines:
        raise ValueError('Search source changed during controls')
    choice = select(p4,p5)
    _write(output/'configuration.lock.json',dict(**choice,p4_sha256=_sha(folder/'p4.json'),
           p5e_sha256=_sha(folder/'p5e.json'), prelock_sha256=_sha(folder/'prelock.json')))
    print(f'Locked P5F configuration from the six-case ladder: {choice["selected"]}',flush=True)
