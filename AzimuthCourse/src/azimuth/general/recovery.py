"""Optional pure three-view recovery. All quantities refer to this scene only."""
import numpy as np
from scipy.spatial.transform import Rotation
from . import environment, selection, interfaces
from .fitting import predict
from .g1 import NATIVE_AXIS

POLICY = 'cp2_recovery_v2'
BUDGET_MM = 10.


def assess(body, mesh, floor, fit, review, inspector):
    ledger = {}
    checks = environment.checks(body, mesh, floor, fit, ledger=ledger)
    ev = selection.evidence(body, mesh, floor, fit, review, checked=checks)
    px, mm = environment.visual(fit, review)
    if not np.isfinite([px, mm]).all():
        raise ValueError('invalid_visual')
    ev.update(visual_px=px, visual_mm=mm, proximity=checks['contact_gaps_mm'],
              part_depth=checks['parts_mm'], root=fit['q'][0].tolist(),
              self_check=inspector.inspect(ledger, fit['q']))
    return ev


def angles(j):
    result = []
    for a, b, c in ((1, 4, 7), (2, 5, 8), (16, 18, 20), (17, 19, 21)):
        u, v = j[b]-j[a], j[c]-j[b]
        result.append(np.degrees(np.arctan2(np.linalg.norm(np.cross(u, v)), u@v)))
    return np.array(result)


def rigid(a, b, delta):
    j, k = (g['joints'].astype(float) for g in (a, b))
    def lengths(x):
        return np.linalg.norm(x[None]-x[:, None], axis=-1)
    return dict(rotations_equal=np.array_equal(a['q'], b['q']),
                displacement_error_mm=max(np.max(abs(b[t].astype(float)-a[t]-delta))
                                          for t in ('joints', 'vertices'))*1000,
                relative_mm=np.max(abs((k-k[0])-(j-j[0])))*1000,
                length_mm=np.max(abs(lengths(k)-lengths(j)))*1000,
                angle_deg=np.max(abs(angles(j)-angles(k))))


def guard(a, b, inv):
    reasons = []
    if not inv['rotations_equal'] or max(inv[k] for k in inv if k != 'rotations_equal') > .001:
        reasons.append('nonrigid')
    if a['self_check'] != b['self_check'] or a['violations'] != b['violations']:
        reasons.append('self_changed')
    if b['ground_mm'] > selection.GROUND_MM:
        reasons.append('ground_residual')
    if b['cad'] not in ('pass', 'fail') or a['cad'] == 'pass' and b['cad'] != 'pass':
        reasons.append('cad_clearance')
    for k in ('pairs', 'inside', 'wrapped', 'depth_mm'):
        if b[k] > a[k]+selection.GROUND_MM:
            reasons.append('increased_'+k)
    for key, d in a['part_depth'].items():
        if b['part_depth'][key] > d+.1:
            reasons.append('regional_depth_'+key)
    for key, pair in a['proximity'].items():
        for side, (x, y) in enumerate(zip(pair, b['proximity'][key])):
            if x <= 5 and y > 8:
                reasons.append('lost_near_'+key+('_ground' if not side else '_cad'))
    if b['visual_px']-a['visual_px'] > 4 or b['visual_mm']-a['visual_mm'] > 8:
        reasons.append('visual')
    return reasons


def recover(body, mesh, floor, off, g, rev, inspector, enable):
    a = assess(body, mesh, floor, g, rev, inspector)
    shift = a['ground_mm']
    reason = ('disabled' if not enable else 'clear' if shift <= selection.GROUND_MM else
              'over_budget' if shift > BUDGET_MM else 'unknown_cad' if not mesh.closed else '')
    rec = dict(original=a, attempted=False, applied=False, requested_mm=shift,
               delta_world_mm=[0., 0., 0.], reason=reason)
    if reason:
        return g, rec
    # Round upward only for representability in both world and exported native frames.
    direction = NATIVE_AXIS.T @ np.array([0., 0., 1.])
    t = (g['t']+direction*shift*.001).astype(np.float32)
    for _ in range(4):
        trial = predict(body, g['q'].copy(), t.copy())
        exported = predict(body, trial['q'], (t-NATIVE_AXIS.T@off).astype(np.float32))
        if min(trial['vertices'][:, 2].min()-floor,
               exported['vertices'][:, 2].min()-(floor-off[2])) >= 0:
            break
        t = np.where(direction, np.nextafter(t, np.copysign(np.float32(np.inf), direction.astype('f'))), t)
    delta = NATIVE_AXIS @ (trial['t'].astype(float)-g['t'])
    if not 0 < delta[2]*1000 <= BUDGET_MM or np.any(delta[:2]):
        rec.update(reason='budget_rounding')
        return g, rec
    b = assess(body, mesh, floor, trial, rev, inspector)
    inv = rigid(g, trial, delta)
    veto = guard(a, b, inv)
    if (floor-off[2])-exported['vertices'][:, 2].min() > selection.GROUND_MM*.001:
        veto.append('export_ground')
    rec.update(attempted=True, trial=b, invariants=inv, trial_world_mm=delta*1000,
               reason='|'.join(veto) or 'accepted', applied=not veto)
    if veto:
        return g, rec
    rec['delta_world_mm'] = delta*1000
    return trial, rec


def effective(entry, shifted):
    return entry['trial'] if shifted and entry['applied'] else entry['original']


def compare(raw, cal, semantic, extra):
    _, veto = selection.choose(raw, cal)
    if not raw['valid'] or not cal['valid']:
        return veto
    if semantic:
        veto = [x for x in veto if x != 'new_crossing']
        veto.extend(interfaces.compare(raw['self_check'], cal['self_check']))
    if extra:
        gap = np.degrees((Rotation.from_rotvec(raw['root']).inv() *
                          Rotation.from_rotvec(cal['root'])).magnitude())
        if gap > 60:
            veto.append('root_jump')
        if (cal['visual_px'] > raw['visual_px'] + 9 and
                cal['visual_mm'] > raw['visual_mm'] + 30):
            veto.append('poor_fit')
    return veto


def decide(entries, options=('C2', 'C3'), semantic=True, shifted=True, extra=True):
    candidates = ('T4', *options)
    ev = {n: effective(entries[n], shifted) for n in candidates}
    viable = [n for n in candidates if ev[n]['valid']]
    if not viable:
        raise ValueError('no usable body candidate')
    raw = ev['T4']
    veto = {n:compare(raw, ev[n], semantic, extra) if ev[n]['valid'] else ['invalid_cp2']
            for n in options}
    def rank(n):
        x = ev[n]
        return (not x['environment_ok'], x['self_check']['blocking'],
                x['long_bone_outliers'], -len(x['joints']), -x['support'],
                x['visual_px']/9+x['visual_mm']/30, options.index(n))
    pool = [n for n in options if n in viable and (not raw['valid'] or not veto[n])]
    if pool:
        stage = min(pool, key=rank)
        reason = 'protected_calibration' if raw['valid'] else 'invalid_raw'
    else:
        stage, reason = 'T4', 'no_safe_calibration'
    return dict(stage=stage, shifted=bool(shifted and entries[stage]['applied']),
                reason=reason, veto=veto, ranking={n: rank(n) for n in pool},
                fallback=[n+':'+v for n in options for v in veto[n]] if stage=='T4' else [])
