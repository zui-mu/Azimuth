"""Runtime-only decisions. Never pass a sample record or scoring labels."""
from .refiner.upper_refiner import upper_quality
from .refiner.visual_fidelity import visual_fidelity


def measure(model, result, asset, route, visual_context):
    profile = upper_quality(model, result['pose'], result['translation'], asset, route,
                            vertices=result['vertices'], semantic=True)
    g = profile['physics']
    hits = {k:v for hand in profile['hands'].values() for k,v in hand['self_triangle_pairs'].items()}
    environment = bool(not profile['physical_lower'] or any(g['intersecting_triangles_by_component'].values())
                       or g['components_enclosed_by_human_mesh'] or g['maximum_sampled_penetration_mm'] > .1)
    missing = sum(not h['semantic_contact'] for h in profile['hands'].values())
    visual = visual_fidelity(result['joints'].numpy(), result['vertices'].numpy(), model, visual_context)
    return dict(body=bool(hits), pairs=hits, environment=environment, missing=missing,
                geometry_metrics=profile, visual_metrics=visual, px=visual['raw_mean_px'],
                constraint_violations=[k for k,v in [('self',hits), ('environment',environment),
                                                      ('contact',missing)] if v])


def select(a, b, policy):
    if policy == 'P2':
        if not b['body']:
            return 'B', 'no_self_collision'
        if not a['body'] and a['environment'] <= b['environment']:
            return 'A', 'clear_alternative'
        return 'B', 'protected_fallback'
    if policy not in ('P3','P4'):
        raise ValueError(policy)
    for field in ('body','environment','missing','px'):
        if a[field] != b[field]:
            return ('A' if a[field] < b[field] else 'B'), field
    return 'B', 'tie'
