"""Descriptive statistics on sealed, public development records only."""
import csv
from collections import defaultdict
import numpy as np


def table(path, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def group_rows(rows):
    yield 'public', rows
    for value in ('original','supp','development'):
        yield value, [x for x in rows if x['group']==value]


def summary(rows, base):
    poses = defaultdict(list)
    for x in rows:
        poses[x['pose']].append(x)
    flags = 'strict action feet_correct hands body_clear collision_free seat_pattern_match seat_bilateral changed semantic double_patch forearm_torso'.split()
    mean = 'mpjpe22 mpjpe55 pelvis seat_left_gap_mm seat_right_gap_mm seat_gap_mae_mm px'.split()
    for side in ('left','right'):
        mean.extend(side+'_'+k for k in ('wrist','elbow','ankle','heel_err','forefoot_err','shoulder_deg','wrist_deg'))
    return dict(n=len(rows), unique=len(poses), all_ok=sum(all(x['strict'] for x in g) for g in poses.values()),
        pct=100*np.mean([x['strict'] for x in rows]),
        hand_torso=sum(any('_hand/torso' in k for k in x['body_hits']) for x in rows),
        lost=sum(int(base[x['i']]['strict'] and not x['strict']) for x in rows),
        gained=sum(int(x['strict'] and not base[x['i']]['strict']) for x in rows),
        worst22=max(x['mpjpe22']-base[x['i']]['mpjpe22'] for x in rows),
        **{k:sum(int(x[k] or 0) for x in rows) for k in flags+['exact','generated']},
        **{k:np.mean([x[k] for x in rows]) for k in mean},
        calls=sum(x['stage']=='post' for x in rows),
        pre_sum=sum(x['pre_s'] for x in rows),post_sum=sum(x['post_s'] for x in rows))
