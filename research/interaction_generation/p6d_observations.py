"""Image-only diagnostics. All distances in pixels or furniture-frame millimetres."""
from collections import Counter

import numpy as np

from .boundary_funnel import decode
from .p4_stage2_pilot import _read
from .p5b_route_a import POINT_NAMES, filtered, read_camera, triangulated
from .p6b_runtime import _body_runtime
from .p7b_shadow_audit import _measure_area, _measure_fold, _pose

EDITABLE = {name: idx for idx, name in POINT_NAMES.items() if idx in (5,6,7,8,9,10,15,16)}


def replace_pixels(cameras, observations, edits):
    """Preserve the detector's confidence, bbox and visibility for a coordinate-only test."""
    dims = {c['id']: (c['width'], c['height']) for c in cameras}
    if not edits or set(edits) - dims.keys():
        raise ValueError('Supply measured edits keyed by calibrated view.')
    result = dict(observations)
    for view, changes in edits.items():
        row = observations[view]
        if row is None or not changes:
            raise ValueError('Edited view needs eligible detector observations.')
        xy = np.array(row[0], dtype=float, copy=True)
        for name, pixel in changes.items():
            uv = np.asarray(pixel, dtype=float)
            if name not in EDITABLE or uv.shape != (2,) or not np.isfinite(uv).all():
                raise ValueError('Unsupported joint or invalid 2D pixel.')
            if row[1][EDITABLE[name]] <= 0 or np.any(uv < 0) or np.any(uv >= dims[view]):
                raise ValueError('Only visible image pixels with positive frozen confidence can be replaced.')
            xy[EDITABLE[name]] = uv
        result[view] = (xy, row[1], row[2])
    return result


class PixelReplay:
    def __init__(self, baseline, raw, edits):
        self.contacts = baseline['runtime_contacts']
        self.gates = baseline['gate_views']
        self.raw = {g['view']: raw[g['view']] if g['global_metrics'] else None for g in self.gates}
        self.edits = edits

    def observations(self, cameras, raw, observations, gates):
        if gates != self.gates:
            raise ValueError('Image gate differed from the paired run.')
        for view, observed in raw.items():
            expected = self.raw[view]
            if (observed is None) != (expected is None) or (expected is not None and
                    not all(np.array_equal(a,b) for a,b in zip(observed,expected,strict=True))):
                raise ValueError('Unedited detector tensors differ from baseline.')
        return replace_pixels(cameras, observations, self.edits)


def image_evidence(cameras, raw, gates, cad, routed=None):
    obs = filtered(cameras, {g['view']: raw[g['view']] if g['global_metrics'] else None for g in gates})
    models = list(map(read_camera, cameras))
    full = triangulated(models, obs, POINT_NAMES)
    held = {c.id:triangulated([other for other in models if other.id != c.id], obs, POINT_NAMES)
            for c in models}
    evidence = {}
    for idx, name in POINT_NAMES.items():
        detected = [c.id for c in models if obs[c.id] is not None and obs[c.id][1][idx] > 0]
        point = full[idx]['point_m']
        residual, drift = {}, {}
        for c in models:
            if point is not None and c.id in detected:
                uv, z = c.project(point)
                if z > 0:
                    residual[c.id] = float(np.linalg.norm(uv-obs[c.id][0][idx]))
            pair = held[c.id][idx]['point_m']
            drift[c.id] = (float(1000*np.linalg.norm(np.subtract(pair,point))) if
                           len(detected)==3 and point is not None and pair is not None else None)
        entry = dict(visible_views=detected, visible_count=len(detected), consensus=full[idx],
                     reprojection_px=residual, leave_one_out_drift_mm=drift)
        if idx in (9,10):
            chosen = routed[str(idx)]['point_m'] if routed else point
            dist = None if chosen is None else float(1000*cad.nearest(np.asarray([chosen]),'table_top').distance_m[0])
            entry.update(wrist_to_finite_table_mm=dist, within_220mm=None if dist is None else dist<=220,
                         source='routed' if routed else 'diagnostic_consensus')
        evidence[name] = entry
    return evidence


def endpoint_shadow(model, model_sha, cad, folder, row):
    selected = row.get('selected')
    if selected is None:
        return dict(status='no_endpoint')
    body, _, verifier = _body_runtime(model,row['shape'])
    q,t = _pose(body, folder/f'{selected}-final.npz', row['selected_sha256'])
    proof = _read(folder/'selected-certificate.json')
    contacts = next(c['boundary']['contacts'] for c in row['candidates'] if c['name']==selected)
    vertices = decode(body,q,t)[0]
    planar = _measure_area(body,vertices,cad,contacts,proof)
    fold = _measure_fold(verifier,vertices,proof['self_intersection'],model_sha,variant='post_selection')
    counts = Counter()
    inside = Counter()
    # Skeletal adjacency or same label; include shoulder/axilla (arm against torso).
    for r in fold['pairs']:
        a,b = r['labels']
        zone = r['anatomical_pair']
        depth = r['geometry']['max_local_depth_mm']
        adjacent = a==b or (a and int(body.parents[a-1])==b) or (b and int(body.parents[b-1])==a)
        adjacent = adjacent or zone in ('upper_arm×torso','pelvis×hip/thigh','head×jaw','distal_foot')
        if adjacent and depth is not None and .5 <= depth <= 2 and any(s['status']=='unknown' for s in r['inside']):
            counts[zone] += 1
        if r['winding_evidence']=='inner_vertex_observed':
            inside[zone] += 1
    return dict(status='measured', selected=selected, pose_sha256=row['selected_sha256'], planar=planar,
                adjacent_unknown_05_20mm=dict(counts), inner_vertex_evidence=dict(inside), fold=fold,
                cad_surface_pairs=proof['cad']['surface_pair_count'], inside_body_vertices=proof['cad']['inside_body_vertices'],
                inside_cad_vertices=proof['cad']['inside_cad_vertices'], physiological_label=None)
