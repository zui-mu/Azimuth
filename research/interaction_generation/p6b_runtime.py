"""P6B runtime. This module receives no reference poses or sealed intent."""

from dataclasses import asdict, dataclass
from pathlib import Path
from shutil import copyfile
import subprocess
from time import perf_counter

import cv2
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from .acceptance import StaticVerifier
from .body import save_shape_pose
from .boundary_funnel import BoundarySpec, analyze, decode
from .camera_registration import project
from .dual_track_evaluator import evaluate
from .hand_seed import dress_hands
from .p4_joint_search import run_joint
from .p4_stage2_pilot import Case, _load_scorer, _pose_sha, _read, _write
from .p5b_route_a import COCO, body_seed, filtered, limb_pairs, primary_observations, read_camera, retarget, triangulated
from .p5b_route_b import RouteB
from .p5c_batch_yield import AXES, CASE_SECONDS, ITERATIONS, OPTIONS, _readings, load_body
from .p5c_proposals import macro_check
from .p5f_search import ResearchOptions
from .p6b_image_gate import foreground, measure
from .p6b_kit import ACTION, INTENT, REGION, _image
from .p6c_seeding import clean_oral_seed, coupled_seed, image_arm_directions, image_arm_error


ARM_COUNTS = {'A_single': 1, 'A_clean_multi': 4, 'A_plus_B_local': 4}
GROUP_SECONDS = 240.
SHAPES = ('neutral', 'short_slender')
ARM_JOINTS = (18, 19, 20, 21)
SPEC = BoundarySpec('standing_brace')
OFF = ResearchOptions(False, False, False, False)
REGISTRATION_FILES = ('effective-cameras.json', 'camera-registration.json')


def effective_cameras(folder, calibrated):
    cameras = _read(folder/'effective-cameras.json')
    frames = [(c['id'], c['width'], c['height']) for c in cameras]
    if frames != [(c['id'], c['width'], c['height']) for c in calibrated]:
        raise ValueError('Effective cameras must preserve the calibrated view order and pixel frames.')
    return cameras


@dataclass(frozen=True)
class RegisteredViews:
    """Camera and gate evidence shared by arms with the same original RGB and CAD."""
    folder: Path
    gates: list
    gate_seconds: float

    @classmethod
    def from_arm(cls, folder, row):
        gate_seconds = row['cost']['image_gate_s'] + row.get('shared_registration_reserved_s', 0.)
        return cls(folder, row['gate_views'], gate_seconds)

    def copy_to(self, folder, calibrated):
        cameras = effective_cameras(self.folder, calibrated)
        views = [c['id'] for c in cameras]
        if views != [gate['view'] for gate in self.gates]:
            raise ValueError('Registered gates and cameras refer to different views.')
        for file in (*REGISTRATION_FILES, *(f'{view}-gate.png' for view in views)):
            copyfile(self.folder/file, folder/file)
        return cameras


def grouped_gate(results):
    if any(r['status'] == 'reject' for r in results):
        return 'reject'
    if results[0]['status'] != 'pass':
        return 'insufficient_evidence'
    # Aux views with an occluded rim can support pose only if their global evidence passed.
    return 'pass'


def role_graph(atlas, cad, points):
    """Confirm table-side evidence for both wrists before assigning the requested brace."""
    graph, evidence = [], []
    for side, wrist in (('left', 9), ('right', 10)):
        hit = points[wrist]['point_m']
        if hit is None:
            return None, evidence
        distance = float(cad.nearest(np.asarray(hit)[None], REGION).distance_m[0])
        evidence.append(dict(part=f'{side}_palm', wrist_to_finite_table_mm=distance*1000,
                             view_support_count=points[wrist].get('support')))
        if distance > .22:
            return None, evidence
        for part, surface in ((f'{side}_palm', REGION), (f'{side}_sole', 'ground')):
            graph.append(dict(body_part=part, surface=surface, role='support',
                              tier='mandatory_core', samples=atlas[part].tolist()))
    return graph, evidence


def _body_runtime(model, shape):
    body, atlas = load_body(model, shape)
    return body, atlas, StaticVerifier(body, **OPTIONS)


def _splice_local(anchor, prior):
    ids = list(ARM_JOINTS)
    a, b = Rotation.from_rotvec(anchor[ids]), Rotation.from_rotvec(prior[ids])
    local = (a.inv()*b).as_rotvec()
    cap = np.deg2rad([20., 20., 25., 25.])
    local *= np.minimum(1., cap/np.linalg.norm(local, axis=1).clip(1.e-8))[:, None]
    q = anchor.copy()
    q[ids] = (a*Rotation.from_rotvec(local)).as_rotvec()
    return q


def candidate_names(arm, prior_ok):
    if arm == 'A_single':
        return ('raw',)
    if arm == 'A_plus_B_local':
        return ('raw', 'settled', 'finite_palm_aim',
                'B_hmr_vposer_local' if prior_ok else 'B_prior_unavailable')
    if arm != 'A_clean_multi':
        raise ValueError(f'Unknown arm: {arm}')
    return ('raw', 'settled', 'coupled_palm_foot', 'coupled_palm_foot_reach')


def _prepare(name, body, cad, q, t, graph, points, prior):
    if name == 'raw':
        return q, t
    if name in ('coupled_palm_foot', 'coupled_palm_foot_reach'):
        return coupled_seed(body, cad, q, t, graph, points, forward_reach=name.endswith('_reach'))
    vertices, joints = decode(body, q, t)
    soles = [vertices[e['samples'], 2] for e in graph if e['surface'] == 'ground']
    raw_min = float(min(s.min() for s in soles))
    delta = np.clip(.0025-raw_min, -.045, .045)
    t = (t+body.model_to_chair.numpy().T @ [0., 0., delta]).astype(np.float32)
    if name == 'settled':
        return q, t
    targets = []
    for edge in graph:
        if edge['surface'] != REGION:
            continue
        i = int(edge['body_part'].startswith('right'))
        offset = vertices[edge['samples']].mean(axis=0)-joints[20+i]
        hit = np.asarray(points[9+i]['point_m'])+offset
        xyz = cad.nearest(hit[None], REGION).closest_m[0]
        targets.append(dict(edge, target_xyz_m=xyz.tolist()))
    q = dress_hands(body, cad, targets, dict(view_axes=AXES,pose_observations=[]), q, t)
    if name == 'B_hmr_vposer_local':
        q = _splice_local(q, prior)
    return q, t


def _outline(mask):
    return mask & ~cv2.erode(mask.astype(np.uint8), None).astype(bool)


def _images(kit, paths, cameras, detector, folder, *, cad, camera_reregister, registered):
    raw, results = {}, []
    receipts, effective = {}, []
    infer_s = gate_s = 0.
    for index, (camera, path) in enumerate(zip(cameras, paths, strict=True)):
        view = camera['id']
        mark = perf_counter()
        rgb = _image(path)
        if rgb.shape[:2] != (camera['height'], camera['width']):
            raise ValueError(f'Native camera dimensions differ for {view}.')
        raw[view] = detector.infer(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        infer_s += perf_counter()-mark
        if registered is not None:
            continue
        mark = perf_counter()
        if camera_reregister:
            # GrabCut uses OpenCV's thread-local RNG during foreground estimation.
            cv2.setRNGSeed(1103 + index)
        person = foreground(rgb, _image(kit/'calibration'/f'{view}-empty.png'), raw[view])
        with np.load(kit/'calibration'/f'{view}-cad.npz', allow_pickle=False) as a:
            expected, rim = a['silhouette'], a['rim']
        if camera_reregister:
            from .cad_reregistration import register_view

            camera, expected, rim, result, receipts[view] = register_view(
                rgb, person, cad, camera, expected.astype(bool, copy=False),
                rim.astype(bool, copy=False), detection=raw[view])
        else:
            result = measure(rgb, expected, rim, person)
        effective.append(camera)
        overlay = rgb.copy()
        overlay[_outline(expected)] = [0, 232, 222]
        overlay[rim] = [236, 81, 212]
        if person is not None:
            overlay[_outline(person)] = [255, 218, 65]
        if camera_reregister:
            stations = (result.get('local') or {}).get('correspondence_xy', {})
            for key, color in (('inlier', (55, 235, 83)), ('offset', (255, 92, 44)),
                               ('missing_station', (255, 70, 65))):
                for xy in stations.get(key, ()):
                    cv2.circle(overlay, tuple(xy), 1, color, -1)
        Image.fromarray(overlay).save(folder/f'{view}-gate.png')
        results.append(dict(view=view, **result))
        gate_s += perf_counter()-mark
    if registered is not None:
        mark = perf_counter()
        effective = registered.copy_to(folder, cameras)
        return raw, registered.gates, effective, infer_s, perf_counter()-mark
    if camera_reregister:
        _write(folder/'effective-cameras.json', effective)
        _write(folder/'camera-registration.json', receipts)
    return raw, results, effective, infer_s, gate_s


def _b_prior(model, folder, cameras, paths, raw, source, q, t):
    route = RouteB(model, folder/'offline-b')
    route._archive, route._historical_boxes = {}, {}
    bound = [dict(c, bbox_xyxy=raw[c['id']][2].tolist()) if raw[c['id']] is not None else c for c in cameras]
    mark = perf_counter()
    bq, bt, hmr = route.predict_hmr(INTENT, bound, paths, source, (q, t))
    hmr_s = perf_counter()-mark
    if hmr['status'] != 'ok':
        return None, dict(hmr=hmr, hmr_s=hmr_s, vposer_s=0.)
    mark = perf_counter()
    bq, _, vp = route.fit_vposer(bq, bt, bound, raw)
    return bq, dict(hmr=hmr, vposer=vp, hmr_s=hmr_s, vposer_s=perf_counter()-mark)


def _reprojection(body, pose, cameras, points):
    _, j = decode(body, *pose)
    distances = []
    for c in cameras:
        row = points[c['id']]
        if row is None:
            continue
        uv, z = project(j[list(COCO.values())], c)
        idx = np.array(list(COCO))
        keep = (row[1][idx] > 0) & (z > .05)
        distances.extend(np.linalg.norm(uv[keep]-row[0][idx[keep]], axis=1))
    return float(np.mean(distances)) if distances else None


def _metrics(proof):
    return dict(strict=proof['status'], checks=proof['checks'],
                cad_pairs=proof['cad']['surface_pair_count'],
                inside_vertices=proof['cad']['inside_body_vertices']+proof['cad']['inside_cad_vertices'],
                self_pairs=proof['self_intersection']['new_pair_count'],
                ground_min_mm=proof['ground_min_mm'],
                contact_count=sum(c['status']=='pass' for c in proof['contacts']))


def _runtime_trial(name, pose, body, cad, verifier, graph, cameras, observations,
                   scorer, folder, deadline, arm_directions, *, capture=None):
    mark = perf_counter()
    q, t = pose
    decision = analyze(body, cad, q, t, graph, SPEC)
    funnel_s = perf_counter()-mark
    result = dict(name=name, pose_sha256=_pose_sha(q,t), boundary=asdict(decision), funnel_s=funnel_s)
    if not decision.accepted:
        return dict(result, failure='boundary_funnel'), None
    active = list(decision.contacts)
    mark = perf_counter()
    initial = verifier.evaluate(q,t,cad,active)
    if capture is not None:
        capture['raw_certificate'] = initial
    if name.startswith('coupled_palm_foot') and perf_counter() < deadline:
        result['before_seed_cleanup'] = _metrics(initial)
        q, initial, result['seed_cleanup'] = clean_oral_seed(verifier, cad, q, t, active, initial)
        result['pose_sha256'] = _pose_sha(q, t)
    save_shape_pose(folder/f'{name}-start.npz', q, t, body.betas.numpy())
    initial_s = perf_counter()-mark
    case = Case(INTENT,SPEC.kind,q,t,(q,t),body,verifier,cad,active,[],AXES,[],{})
    mark = perf_counter()
    allowance = min(CASE_SECONDS, max(0., deadline-mark))
    if mark < deadline:
        states, log = run_joint(case.local(), verifier, q, t, optimized=True, research=OFF,
                               initial_certificate=initial, compensation_joints=decision.unlocked_joints,
                               max_iterations=ITERATIONS, deadline=min(deadline, mark+CASE_SECONDS))
    else:
        states, log = [(q,t)], dict(timed_out=True, started_iterations=0)
    search_s = perf_counter()-mark
    tail = states[-1]
    mark = perf_counter()
    # Runtime-only inferred contact contract. Independent score files are unavailable here.
    evaluation = evaluate(verifier,*tail,cad,active,scorer=scorer,readings=_readings(scorer,INTENT,graph),
                          decision=decision,spec=SPEC,anchor=pose)
    proof = evaluation['strict_certificate']
    final = _metrics(proof)
    _, j = decode(body,*tail)
    macro = macro_check(ACTION,j)[1]
    action = bool(10. <= macro['forward_lean_deg'] <= 70. and max(macro['knee_flex_deg']) <= 75.)
    a,b = (bool(evaluation[key]['physical']) for key in ('track_a','track_b'))
    reprojection = _reprojection(body,tail,cameras,observations)
    initial_data = _metrics(initial)
    if a or b:
        failure = None
    elif proof['status']=='pass':
        failure = 'area_clearance'
    elif initial_data['self_pairs'] > 0 and final['self_pairs'] > 0 and len(states)==1:
        failure = 'starting_self_intersection'
    else:
        failure = 'backend_convergence'
    score = dict(result, initial=initial_data, final=final, brace_macro_diagnostic=action, macro=macro,
                 area_cm2={g['body_part']: g['effective_projected_area_m2']*1e4
                           for g in evaluation['track_a']['support']['groups']},
                 clearance_mm=evaluation['nondeclared_clearance']['minimum_mm'],
                 track_a=a, track_b=b, failure=failure, accepted_steps=len(states)-1,
                 iterations=log.get('started_iterations',0), timed_out=log['timed_out'],
                 final_reprojection_px=reprojection,
                 image_arm_error_deg=image_arm_error(j, arm_directions),
                 initial_cert_s=initial_s, search_s=search_s, final_eval_s=perf_counter()-mark)
    save_shape_pose(folder/f'{name}-final.npz', *tail, body.betas.numpy())
    if capture is not None:
        capture.update(initial_certificate=initial, search_allowance_s=allowance)
    return score, dict(pose=tail, proof=proof, decision=decision, anchor=pose, evaluation=evaluation)


def _select_trial(evaluated, use_image_tie_break):
    return max(enumerate(evaluated), key=lambda item: (
        item[1][0]['failure'] is None, item[1][0]['track_a'], item[1][0]['track_b'],
        item[1][0]['final']['strict']=='pass', item[1][0]['final']['contact_count'],
        -item[1][0]['final']['cad_pairs'], -item[1][0]['final']['self_pairs'],
        (-(item[1][0]['image_arm_error_deg'] or 0.) if use_image_tie_break else 0.), -item[0]))[1]


def search_arm(model, cad, kit, manifest, images, shape, arm, folder, *, diagnostic=None, capture_raw=False,
               camera_reregister=False, registered=None, candidate_pool=None, trial_captures=None):
    """Run one cold-budget arm and return a locked selection before independent scoring."""
    from unified_v1._core.dwpose import DWPose
    from unified_v1.runtime import ASSETS

    if registered is not None and not camera_reregister:
        raise ValueError('Replaying registered cameras requires camera_reregister.')
    if camera_reregister and diagnostic is not None and registered is None:
        raise ValueError('Keypoint diagnostics require the baseline camera registration.')
    if candidate_pool is not None and (arm != 'A_clean_multi' or diagnostic is not None):
        raise ValueError('A research pool requires the unedited route A multi-candidate arm.')
    begin = perf_counter()
    deadline = begin+GROUP_SECONDS
    folder.mkdir()
    cameras = manifest['cameras']
    body, atlas, verifier = _body_runtime(model,shape)
    source = body if shape=='neutral' else load_body(model,'neutral')[0]
    scorer, _ = _load_scorer()
    detector = DWPose(ASSETS)
    data = dict(shape=shape, arm=arm, candidate_limit=ARM_COUNTS[arm], equal_group_cap=4,
                search_group_seconds=GROUP_SECONDS, baseline_p5f=asdict(OFF), candidates=[])
    raw, gates, cameras, infer_s, gate_s = _images(
        kit, images, cameras, detector, folder, cad=cad, camera_reregister=camera_reregister, registered=registered)
    if camera_reregister:
        data['camera_reregister'] = True
    if registered is not None:
        # Reusing the fit must not buy another arm extra search time.
        reserved = max(0., registered.gate_seconds - gate_s)
        deadline -= reserved
        data['shared_registration_reserved_s'] = reserved
    if capture_raw:
        _write(folder/'detector.json', raw)
    data.update(image_gate=grouped_gate(gates), gate_views=gates,
                cost=dict(loading_s=perf_counter()-begin-infer_s-gate_s, dwpose_s=infer_s, image_gate_s=gate_s))
    selected = None

    def done(reason):
        data['first_failed_layer'] = reason
        data['cost']['runtime_wall_s'] = perf_counter()-begin
        _write(folder/'runtime.json',data)
        return data, selected

    if data['image_gate'] != 'pass':
        return done('image_gate')
    for r in gates:
        if not r['global_metrics']:
            raw[r['view']] = None
    mark = perf_counter()
    filtered_raw = filtered(cameras,raw)
    if diagnostic is not None:
        filtered_raw = diagnostic.observations(cameras, raw, filtered_raw, gates)
    models = [read_camera(c) for c in cameras]
    points = triangulated(models,filtered_raw)
    paths = limb_pairs(models,filtered_raw)
    primary, consistent = primary_observations(models,filtered_raw,points,paths)
    data['core_wrist_3d'] = [consistent[k]['point_m'] for k in (9,10)]
    data['cost']['keypoint_fusion_s'] = perf_counter()-mark
    _write(folder/'image-observations.json',dict(raw=raw,points=consistent,limb_routes=paths))
    if any(v is None for v in data['core_wrist_3d']):
        return done('2d_keypoints')
    mark = perf_counter()
    aq,at,front = body_seed(source,cameras,primary,consistent,SPEC.kind)
    data['coarse'] = front
    data['cost']['coarse_fit_s'] = perf_counter()-mark
    if aq is None:
        return done('coarse_placement')
    graph, readout = role_graph(atlas,cad,consistent)
    if diagnostic is not None:
        graph = diagnostic.contacts
    data['role_inference'] = readout
    if graph is None:
        return done('coarse_placement')
    q,t,retarget_info = retarget(source,body,aq,at,cad,SPEC.kind,REGION)
    data['retarget'] = retarget_info
    data['runtime_contacts'] = graph
    data['betas'] = body.betas.numpy()
    prior = None
    if arm=='A_plus_B_local':
        mark = perf_counter()
        try:
            if any(not r['global_metrics'] for r in gates):
                b_meta = dict(status='triplet_global_evidence_unavailable')
            else:
                prior, b_meta = _b_prior(model,folder,cameras,images,raw,source,aq,at)
        except (RuntimeError,ValueError,OSError,subprocess.SubprocessError) as exc:
            b_meta = dict(error=str(exc))
        data.update(prior=b_meta, prior_available=prior is not None)
        data['cost']['b_local_s'] = perf_counter()-mark
    evaluated = []
    arm_directions = image_arm_directions(consistent)
    prepared = None
    if candidate_pool is not None:
        mark = perf_counter()
        prepared = candidate_pool(body, cad, q, t, graph, consistent, cameras, raw, primary, gates)
        if len(prepared) > ARM_COUNTS[arm]:
            raise ValueError('The research pool exceeded the online candidate cap.')
        data['cost']['pool_generation_rank_s'] = perf_counter()-mark
        if not prepared:
            return done('empty_reachable_pool')
    names = prepared if prepared is not None else candidate_names(arm, prior is not None)
    for name in names:
        if perf_counter() >= deadline:
            data['candidates'].append(dict(name=name, failure='group_budget_exhausted'))
            break
        if name=='B_prior_unavailable':
            data['candidates'].append(dict(name=name, failure='b_prior_unavailable'))
            continue
        mark = perf_counter()
        pose = prepared[name] if prepared is not None else _prepare(name,body,cad,q,t,graph,consistent,prior)
        prep_s = perf_counter()-mark
        capture = {} if trial_captures is not None else None
        extra = {'capture': capture} if capture is not None else {}
        receipt, outcome = _runtime_trial(name, pose, body, cad, verifier, graph, cameras,
                                          primary, scorer, folder, deadline, arm_directions, **extra)
        if trial_captures is not None:
            trial_captures[name] = (receipt, outcome, capture)
        receipt['candidate_prep_s'] = prep_s
        receipt['elapsed_until_candidate_s'] = perf_counter()-begin
        data['candidates'].append(receipt)
        if outcome:
            evaluated.append((receipt,outcome))
    if evaluated:
        receipt, selected = _select_trial(evaluated, arm == 'A_clean_multi')
        data['selected'] = receipt['name']
        data['selected_sha256'] = _pose_sha(*selected['pose'])
        data['search_group_deadline_exceeded'] = perf_counter() > deadline
        _write(folder/'selected-certificate.json',selected['proof'])
        return done(receipt['failure'] or ('group_budget_exhausted' if
                    data['search_group_deadline_exceeded'] else None))
    return done(data['candidates'][0]['failure'] if data['candidates'] else 'group_budget_exhausted')
