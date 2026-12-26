"""Pure three-view selection on scene-space evidence only. No evaluation assets."""
from itertools import product
import numpy as np
from . import interfaces, recovery
from .consistency import EDGES, length, remap, joint
from .g1 import JOINT_IDS, POINT_NAMES, INNER_PX, MIN_PARALLAX_DEG

POLICY = 'cp2_evidence_v3'
STATUSES = ('reconstruction_status', 'skeleton_reliability', 'geometry_status')
REGIONS = dict(torso=[0, 1, 6, 7], left_arm=[0, 2, 4], right_arm=[1, 3, 5],
               left_leg=[6, 8, 10], right_leg=[7, 9, 11])
ORDER = ('T4', 'C2', 'C3')


def weighted(x, w):
    return float(np.average(x, weights=w)) if w.sum() else None


def visual(raw, points):
    """Fixed denominators. Each visible singleton has only its own slot."""
    ok = raw.effective_valid()
    weights = np.where(ok, raw.raw_confidence, 0.)
    uv = np.zeros_like(raw.uv_px)
    for v, cam in enumerate(raw.cameras):
        for j, x in enumerate(points):
            uv[v, j], z = cam.project(x)
            if z <= 0 or not np.isfinite(uv[v, j]).all():
                raise ValueError('invalid_common_projection')
    delta = np.where(ok[..., None], uv - raw.uv_px, 0.)
    labelled = np.linalg.norm(delta, axis=-1)
    matched = labelled.copy()
    identity = weights.copy()
    flips = []
    for v in range(3):
        for i in range(0, 12, 2):
            pair = slice(i, i+2)
            if not ok[v, pair].all():
                identity[v, pair] = 0.
                continue
            y = raw.uv_px[v, pair]
            identity[v, pair] *= min(1., np.linalg.norm(y[0]-y[1])/(2*INNER_PX))
            # Uniform pair weight keeps even the per-side denominator invariant.
            weights[v, pair] = weights[v, pair].mean()
            opposite = np.linalg.norm(uv[v, pair]-y[::-1], axis=-1)
            if opposite.sum() < labelled[v, pair].sum():
                matched[v, pair] = opposite
                flips.append((v, i))

    def stats(ix):
        w = weights[:, ix]
        out = dict(slots=int(ok[:, ix].sum()), weight=float(w.sum()))
        for name, x in [('label', labelled), ('position', matched)]:
            # Linear growth near zero, logarithmic tail with the G1 inlier scale.
            loss = INNER_PX*np.arcsinh(x[:, ix]/INNER_PX)
            out[name] = weighted(loss, w)
            out[name+'_view'] = [weighted(a, b) for a, b in zip(loss, w)]
        out['paired_label'] = weighted(INNER_PX*np.arcsinh(labelled[:, ix]/INNER_PX),
                                       identity[:, ix])
        return out
    return dict(total=stats(list(range(12))), regions={n: stats(i) for n, i in REGIONS.items()},
                slots=[stats([j]) for j in range(12)], weight=weights, identity=identity,
                projection_px=uv, position_switch=flips, mask=ok)


def bones(tri, rest):
    p, ok = tri['points_m'], tri['valid_3d']
    errors = [abs(length(p, a, b)/length(rest, a, b)-1) if ok[a] and ok[b] else None
              for a, b in EDGES[:8]]
    strong = (tri['support_views'] & ~tri['occluded']).sum(1) >= 2
    strong &= ok & (tri['parallax_deg'] >= MIN_PARALLAX_DEG) & (tri['reliability_3d'] >= .16)
    return dict(errors=errors, strong=np.flatnonzero(strong).tolist(),
                estimated=np.flatnonzero(~ok).tolist(), support=tri['support_views'],
                assignment=tri['assignment'], parallax=tri['parallax_deg'],
                reliability=tri['reliability_3d'], visible=tri['support_views'] & ~tri['occluded'])


def axis_weight(p, rest, start):
    """Only a weak anatomical orientation hint. Crossed legs can be correct."""
    axes = [p[i]-p[i+1] for i in (0, 6)]
    if any(not np.isfinite(x).all() or np.linalg.norm(x) < .55*length(rest, i, i+1)
           for x, i in zip(axes, (0, 6))):
        return 0.
    u, v = (a/np.linalg.norm(a) for a in axes)
    weight = max(0., float(u@v))
    for j in (start+2, start+4):
        if not np.isfinite(p[j:j+2]).all() or (p[j]-p[j+1])@axes[start//6] <= 0:
            return 0.
    return weight


def masks(ix, start):
    return tuple(sum(1 << v for v in range(3) if ix[v, j] != j)
                 for j in range(start, start+6, 2))


def hypotheses(raw, rest, start, tris):
    """Re-triangulate on original rays. Each bit swaps one pair in one view."""
    layers = []
    for j in range(start, start+6, 2):
        layer = {}
        for code in range(8):
            vs = [v for v in range(3) if code & (1 << v)]
            if any(not raw.effective_valid()[v, j:j+2].all() for v in vs):
                continue
            ix = np.tile(np.arange(12), (3, 1))
            ix[vs, j:j+2] = [j+1, j]
            c = remap(raw, ix)
            pair = []
            for i in (j, j+1):
                r = joint(c, i)
                p = r['point_m']
                views = [v for v, cam in enumerate(c.cameras) if cam.id in r['support']]
                if (p is None or len(views) < 2 or r['parallax_deg'] < MIN_PARALLAX_DEG
                        or any(c.cameras[v].project(p)[1] <= 0 for v in views)):
                    pair.append(None)
                else:
                    pair.append(dict(point=p, views=views, angle=r['parallax_deg'],
                                     error=list(r['reproj_px'].values())))
            layer[code] = pair
        layers.append(layer)
    def assess(code):
        rows = [r for layer, k in zip(layers, code) for r in layer[k]]
        err = []
        for j in range(4):
            a, b = rows[j], rows[j+2]
            if a and b:
                measured = np.linalg.norm(np.subtract(a['point'], b['point']))
                err.append(abs(measured/length(rest, start+j, start+j+2)-1))
        good = [r for r in rows if r]
        px = [x for r in good for x in r['error']]
        # Different coverage cannot win just by losing a long bone.
        rank = (6-len(good), sum(x > .2 for x in err),
                -sum(len(r['views']) for r in good), float(np.mean(err)) if err else 1.,
                float(np.mean(px)) if px else 1e6)
        return dict(code=code, rank=rank, rays=rows, errors=err)
    pool = {k: assess(k) for k in product(*layers)}
    # Whole-chain exchanges are observationally symmetric. Do not break that
    # symmetry by using sub-millimetre asymmetry of the neutral model.
    ranked = sorted(pool.values(), key=lambda r: r['rank'])
    best = ranked[0]
    runner = ranked[1] if len(ranked) > 1 else None
    gap = np.subtract(runner['rank'], best['rank']).tolist() if runner else None
    reverse = tuple(7-k for k in best['code'])
    anchored = [r for r in ranked if r['code'][0] == 0]
    first = anchored[0]
    lead = np.subtract(anchored[1]['rank'], first['rank']).tolist() if len(anchored)>1 else None
    anchor = best['rank'][:3] == first['rank'][:3]
    decisive = bool(lead and anchor and not first['rank'][0] and not first['rank'][1]
                    and (lead[0] > 0 or lead[1] > 0 or lead[2] > 0 or lead[3] > .08))
    proposals = {n: masks(t['assignment'], start) for n, t in tris.items()}
    return dict(count=len(pool), raw=pool[(0, 0, 0)], full_swap=pool.get((7, 7, 7)),
                distal_swap=pool.get((0, 0, 7)), best=best, runner=runner, gap=gap,
                assigned={n: pool.get(k) for n, k in proposals.items()},
                codes=proposals, mirror=pool.get(reverse), anchored_best=first, anchored_gap=lead, decisive=decisive)


def adjacent():
    result = {}
    for side, i in [('left', 0), ('right', 1)]:
        for a, b, root in [('torso', 'upper_arm', 16), ('upper_arm', 'forearm', 18),
                           ('forearm', 'hand', 20), ('torso', 'thigh', 1),
                           ('thigh', 'calf', 4), ('calf', 'foot', 7)]:
            pair = sorted(x if x == 'torso' else side+'_'+x for x in (a, b))
            result['interface|'+'|'.join(pair)] = (root+i, (0 if root >= 16 else 6)+i)
    return result


def patches(body, fit, check, key, root):
    labels = interfaces.ownership(body.weights.numpy(), body.faces)[1]
    edges = [set((a, b)) for a, b in check['strict_ids']
             if sorted((labels[a], labels[b])) == key.split('|')[1:]]
    if not edges or len(edges) != check['groups'][key]:
        return []
    f, v = body.faces, fit['vertices'].astype(float)*1000
    components = []
    for pair in edges:
        ids = set(f[list(pair)].ravel())
        rest = []
        for faces, vertices in components:
            if ids & vertices:
                pair.update(faces)
                ids.update(vertices)
            else:
                rest.append((faces, vertices))
        components = rest + [(pair, ids)]
    out = []
    for faces, ids in components:
        tri = v[f[sorted(faces)]]
        lengths = np.linalg.norm(tri-np.roll(tri, 1, axis=1), axis=-1)
        area = np.linalg.norm(np.cross(tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0]), axis=1).sum()/2
        scale = np.median(lengths)
        extent = np.linalg.norm(np.ptp(v[list(ids)], axis=0))
        radius = np.linalg.norm(v[list(ids)]-fit['joints'][root]*1000, axis=1).max()
        subset = np.array([(i, j) for i, j in check['strict_ids'] if i in faces and j in faces])
        u, w = v[f[subset]].transpose(1, 0, 2, 3)/1000
        span = np.minimum(interfaces._straddle_mm(u, w), interfaces._straddle_mm(w, u)).max()
        if scale <= 0:
            return []
        out.append(dict(face_ids=sorted(faces), faces=len(faces), area_mm2=area, extent_mm=extent,
                        edge_mm=scale, span_mm=span, span_ratio=span/scale, radius_mm=radius,
                        bounded=bool(span/scale <= .5 and extent <= 10*scale and radius <= 150
                                     and area <= 24*scale**2)))
    return out


def local_review(body, fit, a, b, reasons, delta):
    """Only a bounded interface may regain eligibility. Never rewrite self status."""
    tests = {}
    if not reasons or not all(r.startswith('local_span:') for r in reasons):
        return False, tests
    for reason in reasons:
        key = reason.split(':', 1)[1]
        if key not in adjacent():
            tests[key] = dict(eligible=False, reason='outside_adjacency')
            continue
        root, start = adjacent()[key]
        parts = patches(body, fit, b, key, root)
        side = 'left_' if start % 2 == 0 else 'right_'
        family = ('thigh', 'calf', 'foot') if start >= 6 else ('upper_arm', 'forearm', 'hand')
        chain = {side+x for x in family}
        def remote(c):
            keys = [k for k in c['groups'] if k.startswith('blocking|') and chain.intersection(k.split('|'))]
            return (sum(c['groups'][k] for k in keys), max((c['span_mm'][k] for k in keys), default=0.))
        before, after = remote(a), remote(b)
        stable = all(b['groups'][k] <= a['groups'].get(k, 0)
                     and b['span_mm'][k] <= a['span_mm'].get(k, 0.)
                     for k in b['groups'] if k.startswith('blocking|'))
        ids = {start, start+2, start+4}
        rules = dict(bounded=bool(parts) and all(p['bounded'] for p in parts)
                     and sum(p['faces'] for p in parts) <= 32
                     and b['groups'][key]-a['groups'].get(key, 0) < 32,
                     related_gain=bool(ids.intersection(delta['gained']) or start//6 in delta['repair']),
                     stereo=ids.issubset(delta['strong']), remote=all(y < x for x, y in zip(before, after)),
                     no_worse=stable, visual=delta['position'] < 0 and delta['label'] <= 0,
                     bone=delta['bone_gain'], regional=not delta['alerts'])
        tests[key] = dict(parts=parts, remote_before=before, remote_after=after,
                          rules=rules, eligible=all(rules.values()))
    return all(t['eligible'] for t in tests.values()), tests


def compare_evidence(a, b, shifts, chains, n):
    def diff(x, y, key):
        return None if x[key] is None else y[key]-x[key]
    strong = set(a['strong'])
    delta = dict(gained=sorted(set(b['strong'])-strong), lost=sorted(strong-set(b['strong'])),
                 strong=b['strong'], shift_mm=shifts, alerts=[], repair=[], identity={},
                 regions={}, support_conflict=np.flatnonzero((a['support'] != b['support']).any(1)))
    for name in ('position', 'label'):
        delta[name] = diff(a['total'], b['total'], name)
    for k, x in a['regions'].items():
        y = b['regions'][k]
        delta['regions'][k] = {t: diff(x, y, t) for t in ('label', 'position', 'paired_label')}
        if (delta['regions'][k]['position'] or 0) > INNER_PX/2:
            delta['alerts'].append('regional:'+k)
    pairs = [(x, y) for x, y in zip(a['errors'], b['errors']) if x is not None and y is not None]
    db = np.mean([y-x for x, y in pairs]) if pairs else None
    delta.update(bone_delta=db, bone_gain=db is not None and db < -.01)
    for i, chain in enumerate(chains):
        start = 6*i
        codes = chain['codes']
        ids = set(range(start, start+6))
        known = (chain['decisive'] and b['direction'][i] >= .5 and ids.issubset(b['strong'])
                 and all(np.count_nonzero(b['identity'][:, j] > .15) >= 2 for j in ids))
        verdict = 'uncertain'
        if known:
            best = chain['anchored_best']['code']
            if codes[n] == best:
                verdict = 'supported_relative_to_girdle'
                if codes['T4'] != best:
                    delta['repair'].append(i)
            elif codes['T4'] == best:
                delta['alerts'].append('identity_loss:'+str(i))
        delta['identity'][i] = verdict
        for j in ids:
            x, y = a['slots'][j], b['slots'][j]
            if j not in strong:
                continue
            dp = diff(x, y, 'position')
            dl = diff(x, y, 'paired_label')
            if (dp is not None and dp > INNER_PX/2 or
                    dl is not None and dl > INNER_PX/2 and i not in delta['repair'] or
                    shifts[j] > 100 and i not in delta['repair'] and
                    (j not in b['strong'] or j in delta['support_conflict'] or (dp or 0) > 0)):
                delta['alerts'].append('joint:'+POINT_NAMES[j])
    return delta


def same(x, y):
    return all(np.array_equal(x[k], y[k]) for k in ('q', 't'))


def decide(body, raw, entries, fits, tris):
    """Inputs are the retained versions after one recovery attempt per candidate."""
    risks = {k: recovery.effective(entries[k], True) for k in ORDER}
    viable = [k for k in ORDER if risks[k]['valid']]
    if not viable:
        raise ValueError('no usable body candidate')
    rest = body.rest_joints.numpy()[JOINT_IDS]
    common, groups, deltas, exceptions, original, veto, rank = {}, {}, {}, {}, {}, {}, {}
    for k in viable.copy():
        tri = tris[k]
        try:
            ev = visual(raw, fits[k]['joints'][JOINT_IDS])
        except ValueError as error:
            risks[k] = dict(valid=False, reason=str(error))
            viable.remove(k)
            continue
        ev.update(bones(tri, rest), own_px=risks[k]['visual_px'],
                  direction=[axis_weight(tri['points_m'], rest, i) for i in (0, 6)])
        common[k] = ev
        key = next((x for x in groups if same(fits[k], fits[x])), k)
        groups.setdefault(key, []).append(k)
    if not viable:
        raise ValueError('no projectable candidate')
    chains = [hypotheses(raw, rest, i, {k: tris[k] for k in viable}) for i in (0, 6)]
    a = risks['T4']
    for k in ORDER:
        b = risks[k]
        original[k] = [] if k == 'T4' or not a['valid'] or not b['valid'] else recovery.compare(a, b, True, True)
        veto[k] = list(original[k]) if b['valid'] else ['invalid']
        if k not in viable:
            continue
        x = common[k]
        block = b['self_check']['blocking']
        if not a['valid']:
            rank[k] = (not b['environment_ok'], block, -len(x['strong']), x['total']['position'], ORDER.index(k))
            continue
        shifts = np.linalg.norm(fits[k]['joints'][JOINT_IDS]-fits['T4']['joints'][JOINT_IDS], axis=1)*1000
        delta = compare_evidence(common['T4'], x, shifts, chains, k)
        deltas[k] = delta
        raw_block = a['self_check']['blocking']
        if k != 'T4':
            if same(fits[k], fits['T4']):
                veto[k].append('same_as_raw')
            elif delta['position'] is None:
                veto[k].append('no_common_observations')
            else:
                release, tests = local_review(body, fits[k], a['self_check'], b['self_check'],
                                              original[k], delta)
                exceptions[k] = tests
                if release:
                    veto[k] = []
                veto[k].extend(delta['alerts'])
                if delta['lost']:
                    veto[k].append('lost_reliable')
                if delta['position'] > 1. or (delta['label'] > 1. and not delta['repair']):
                    veto[k].append('common_regression')
                if delta['bone_delta'] is None or delta['bone_delta'] > .02:
                    veto[k].append('bone_conflict')
                gains = [name for name, ok in (
                    ('identity', delta['repair']), ('coverage', delta['gained']),
                    ('blocking', block < raw_block), ('environment', b['environment_ok'] and not a['environment_ok']),
                    ('bone', delta['bone_gain']), ('position', delta['position'] < -.25),
                    ('cad', a['depth_mm']-b['depth_mm'] > 1.)) if ok]
                delta['gains'] = gains
                if not gains:
                    veto[k].append('no_proven_gain')
        if not veto[k]:
            # T4 participates with zero improvement. Small changes are treated as ties.
            rank[k] = (-len(delta['repair']), -len(delta['gained']), block,
                       not b['environment_ok'], -int('cad' in delta.get('gains', [])),
                       -int(delta['bone_gain']), int((delta['position'] or 0)/.25),
                       b['self_check']['unresolved'], float(shifts.max()), ORDER.index(k))
    # A duplicate may have different support quality. Keep one eligible origin.
    winners = [min((k for k in group if k in rank), key=rank.get)
               for group in groups.values() if any(k in rank for k in group)]
    stage = min(winners, key=rank.get)
    r = risks[stage]
    x = common[stage]
    fallback = [k+':'+v for k in ORDER[1:] for v in veto[k]] if stage == 'T4' else []
    if stage == 'T4' and len(rank) > 1:
        fallback.append('raw_rank_or_tie')
    reason = ('sole_valid' if len(viable) == 1 else 'invalid_raw' if not a['valid'] else
              'raw_retained' if stage == 'T4' else '+'.join(deltas[stage]['gains']))
    uncertain = (len(x['strong']) < 12 or not a['valid'] or
                 'uncertain' in deltas[stage]['identity'].values())
    return dict(invalid={k:r.get('reason') for k,r in risks.items() if not r['valid']},
                stage=stage, shifted=bool(entries[stage]['applied']), reason=reason, fallback=fallback,
                reconstruction_status='COMPLETE', skeleton_reliability='UNCERTAIN' if uncertain else 'SUPPORTED',
                geometry_status='FAIL' if not r['environment_ok'] or r['violations'] else r['self_check']['status'],
                common=common, chains=chains, deltas=deltas, original_veto=original, veto=veto,
                exceptions=exceptions, equivalent=groups, ranking=rank, candidates=winners,
                changed=not same(fits[stage], fits['T4']) if a['valid'] else None)
