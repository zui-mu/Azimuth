"""Custodian-side helpers. No dataset discovery or inference here."""
from collections import Counter

import numpy as np

from azimuth.stages import load_stage

COHORTS = {'historical531': 531, 'historical96': 96, 'new180': 180}
MIRROR = [0, 2, 1, 3, 5, 4, 6, 8, 7, 9, 11, 10, 12, 14, 13, 15, 17, 16, 19, 18, 21, 20]


def lineage(cohorts, incoming, initializers, *, expected=COHORTS, count=72):
    """Custodian normalizes each source to family/pose digest/RGB digests/joints_m."""
    if {k: len(v) for k, v in cohorts.items()} != expected or len(incoming) != count:
        raise ValueError('Incomplete lineage')
    if not initializers or not all(initializers.values()):
        raise ValueError('Missing upstream training receipts')

    def unpack(row):
        j = np.asarray(row['joints_m'], dtype=float)[:22]
        if j.shape != (22, 3) or not np.isfinite(j).all():
            raise ValueError('Invalid geometry')
        if not row['family'] or not row['pose'] or not row['rgb']:
            raise ValueError('Missing identity')
        return j - j[0]

    conflicts = Counter()
    for group, rows in cohorts.items():
        points = np.stack([unpack(r) for r in rows])
        for item in incoming:
            q = unpack(item)
            for key in ('family', 'pose'):
                conflicts[group + '/' + key] += int(any(item[key] == r[key] for r in rows))
            conflicts[group + '/rgb'] += int(any(set(item['rgb']).intersection(r['rgb']) for r in rows))
            for name, target in [('direct', q), ('mirror', q[MIRROR]*[-1, 1, 1])]:
                mm = 1000*np.linalg.norm(points-target, axis=2).mean(1)
                conflicts[group + '/' + name] += int(mm.min() < 5)
    return dict(conflicts=conflicts, clear=not any(conflicts.values()), sources=initializers)


def score_run(root, evaluate_arrays):
    return {stage: evaluate_arrays(load_stage(root, stage))
            for stage in ('pre_selected', 'post_selected_before', 'post_selected')}


def verdict(ids, results, *, count=72):
    """results[(id, profile)] = post metrics, or None for an execution failure."""
    if len(ids) != count or len(set(ids)) != count:
        raise ValueError('Denominator mismatch')
    pairs = [(i, p) for i in ids for p in ('A', 'P3', 'D300')]
    missing = [k for k in pairs if k not in results]
    failures = [k for k in pairs if results.get(k) is None]
    wins = {p: sum(bool((results.get((i, p)) or {}).get('strict')) for i in ids)
            for p in ('A', 'P3', 'D300')}
    lost, new_hits, regressions = [], [], []
    for i in ids:
        a, b = (results.get((i, p)) for p in ('A', 'P3'))
        if a and b:
            if a['strict'] and not b['strict']:
                lost.append(i)
            if a['body_clear'] and not b['body_clear']:
                new_hits.append(i)
            delta = b['mpjpe22'] - a['mpjpe22']
            if not np.isfinite(delta) or delta > 5:
                regressions.append(i)
    return dict(denominator=count, missing=missing, failures=failures, strict=wins,
                technical=not failures, lost=lost, new_hits=new_hits, over5=regressions,
                capability=not (failures or lost or new_hits or regressions) and wins['P3'] > wins['A'],
                physical='NOT_CERTIFIED')
