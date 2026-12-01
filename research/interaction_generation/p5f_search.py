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
    p5f_shape_scaled_proxy: bool = False

    @property
    def enabled(self):
        return any(vars(self).values())


def contact_debt(vertices, cad, contacts):
    from .p5f_geometry import contact_deficit

    # Articulated body-surface edges stay with the original joint objective.
    return tuple(contact_deficit(vertices, cad, edge)['missing_gap_mm'] for edge in contacts
                 if edge['surface'] == 'ground' or edge['surface'] in cad.regions)


def contacts_preserved(before,after):
    return all(a>0. or b==0. for a,b in zip(before,after,strict=True))


def escape_progress(before, after, contacts_before, contacts_after):
    """Permit depth/footprint tradeoffs within existing blocked regions only."""
    if any(not old.blocked and new.blocked for old,new in zip(before,after,strict=True)):
        return False
    if not contacts_preserved(contacts_before,contacts_after):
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


HEAD_SCOPES = {(15,22), (9,15), (9,22)} | {(head, arm) if head < arm else (arm,head)
    for head in (15,22) for arm in (16,17,18,19,20,21)}


def measured_radius(vertices, a, b, nominal):
    """Robust local cross-sectional radius from the shaped rest skin."""
    axis = b-a
    squared = float(axis@axis)
    if len(vertices)<3 or squared<1.e-10:
        return nominal
    relative = vertices-a
    fraction = relative@axis/squared
    points = (fraction>=.10)&(fraction<=.90)
    if np.count_nonzero(points)<3:
        return nominal
    radii = np.linalg.norm(relative[points]-fraction[points,None]*axis,axis=1)
    return float(np.clip(np.quantile(radii,.75)*.88,.65*nominal,1.50*nominal))


def shape_proxies(body, caps):
    labels = body.weights.numpy().argmax(axis=1)
    template = body.template.numpy()
    skeleton = body.rest_joints.numpy()
    result = caps.copy()
    # The spine segments use their entire skin band. Limbs use the skin between endpoints.
    groups = ((6,9,12,13,14), (0,1,2,3,6,9), (16,18), (17,19), (18,20), (19,21),
              (1,4), (2,5), (4,7), (5,8))
    for i,(a,b,nominal) in enumerate(caps):
        skin = template[np.isin(labels, groups[i])]
        result[i,2] = measured_radius(skin,skeleton[int(a)],skeleton[int(b)],nominal)
    head_skin = template[labels==15]
    jaw_skin = template[labels==22]
    head = measured_radius(head_skin,skeleton[15],skeleton[15]+(skeleton[15]-skeleton[12]),.065)
    jaw = measured_radius(jaw_skin,skeleton[22],skeleton[22]+.65*(skeleton[22]-skeleton[15]),.035)
    return result, np.r_[head,jaw,result[2:4,2]]


def stage_free_axes(base_axes, base_free, stage_axes):
    """Align free-arm priors by axis identity after optional joint expansion."""
    free = {tuple(axis) for axis,enabled in zip(base_axes,base_free,strict=True) if enabled}
    return np.array([tuple(axis) in free for axis in stage_axes],dtype=bool)


def head_proxy_rows(joints, radii):
    from .solver_core import segment_distance

    head = joints[:,[15,22,15,22]]
    shoulders, elbows = joints[:,[16,16,17,17]],joints[:,[18,18,19,19]]
    shoulders = .62*shoulders+.38*elbows
    gap = segment_distance(head,head,shoulders,elbows)
    return 1.1*np.maximum(radii[[0,1,0,1]]+radii[[2,2,3,3]]-gap-.010,0.)
