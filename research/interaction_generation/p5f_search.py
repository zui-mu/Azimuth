"""Optional policies for the P5F controlled joint-search experiment."""

from dataclasses import dataclass
from collections import defaultdict

import numpy as np

from .geometry import SURFACE_EPS_M


@dataclass(frozen=True)
class ResearchOptions:
    p5f_net_escape_gate: bool = False
    p5f_stage_a_arms: bool = False
    p5f_witness_cap: bool = False

    @property
    def enabled(self):
        return any(vars(self).values())


def contact_debt(vertices, cad, contacts):
    from .p5f_geometry import contact_deficit

    # Articulated body-surface edges stay with the original joint objective.
    return tuple(contact_deficit(vertices, cad, edge)['missing_gap_mm'] for edge in contacts
                 if edge['surface'] == 'ground' or edge['surface'] in cad.regions)


def escape_progress(before, after, contacts_before, contacts_after):
    """Permit depth/footprint tradeoffs within existing blocked regions only."""
    if any(not old.blocked and new.blocked for old,new in zip(before,after,strict=True)):
        return False
    if any(a == 0. and b > 0. for a,b in zip(contacts_before,contacts_after,strict=True)):
        return False
    if any(b.depth > a.depth+.00025 for a,b in zip(before, after, strict=True)):
        return False
    depth, depth_next = (max(p.depth for p in pair) for pair in (before,after))
    depth_sum, depth_sum_next = (sum(p.depth for p in pair) for pair in (before,after))
    if depth_next > depth+SURFACE_EPS_M or depth_sum_next > depth_sum+SURFACE_EPS_M:
        return False
    cleared = any(a.blocked and not b.blocked for a,b in zip(before,after,strict=True))
    count, count_next = (sum(v>0. for v in values) for values in (contacts_before,contacts_after))
    if count_next > count:
        return False
    if cleared or depth-depth_next >= .000125 or depth_sum-depth_sum_next >= .000125:
        return True
    if count_next < count or sum(contacts_before)-sum(contacts_after) >= .25:
        return True
    extent, extent_next = (sum(p.extent for p in pair) for pair in (before,after))
    return extent-extent_next > max(1.e-12,.03*extent) and sum(contacts_after) <= sum(contacts_before)+.125


def cad_regions(proof, face_labels, vertex_labels):
    labels = {int(face_labels[i]) for i,_ in proof['surface_pairs']}
    labels.update(map(int,vertex_labels[proof['inside_body_ids']]))
    regions = np.array([0,1,2,0,1,2,0,1,2,0,1,2,0,3,4,5,3,4,3,4,3,4,5,5,5])
    result = {int(regions[i]) if i < len(regions) else 6+(i-25)//15 for i in labels}
    if len(proof['inside_cad_ids']):
        result.add('cad_containment')
    return result


def next_damping(damping, improved, violated):
    if improved:
        return max(damping*.7,5.e-5)
    return min(damping*2,.024) if violated else damping*4


def arm_escape_axes(rotation_ids, blocking_regions):
    labels = {joint for pair in blocking_regions for joint in pair}
    sides = [{13+side,16+side,18+side,20+side} for side in range(2)]
    active = [joint for side in sides if side & labels for joint in side]
    return rotation_ids[np.isin(rotation_ids[:,0],active)]


def stage_a_budget(iterations, active_arm_axes):
    return (iterations+1)//2 if len(active_arm_axes) else (2*iterations+2)//3


def witness_indices(groups, active, cap=80):
    if len(groups) <= cap:
        return list(range(len(groups)))
    buckets = defaultdict(list)
    for index, group in enumerate(groups):
        buckets[group].append(index)
    ranked_groups = sorted(buckets, key=lambda group: (group not in active,buckets[group][0]))
    quota = [buckets[g][rank] for rank in range(4) for g in ranked_groups if rank < len(buckets[g])]
    reserved = set(quota)
    quota.extend(i for i in range(len(groups)) if i not in reserved)
    return sorted(quota[:cap])


def stratified_witnesses(neighborhood, vertices, active, log):
    witnesses = neighborhood.witnesses(vertices,limit=None)
    groups = list(map(tuple,np.sort(neighborhood.labels[witnesses.pairs],axis=1)))
    selected = witness_indices(groups,active)
    kept = {groups[i] for i in selected}
    discarded = active & (set(groups)-set(groups[:80]))
    log.setdefault('witness_strata',[]).append(dict(available=len(groups),used=len(selected),
        original_missed_active=sorted(discarded), restored_active=sorted(discarded&kept)))
    return type(witnesses)(witnesses.pairs[selected],witnesses.support[selected],witnesses.axes[selected])
