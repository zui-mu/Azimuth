"""Finite skin evidence and external support assembly. No inferred task or force labels."""
import math

import numpy as np

from azimuth.core.intent_record import declaration, validate_relation
from azimuth.furniture.geometry import Rectangle
from azimuth.human.contact_sites import skin_sites
from .joint_limits import TEMPLATE
from .policies import SURFACE_EPS_M, aggregate
from .statics import equilibrium, estimated_com


GAP = .010
LOAD = ("load", "support")
REQUIRED = ("contact", "support", "statics")


def parameters(policy, task, intent):
    allowed = {"expanded/1": ("seat",), "placement/1": ("sit_seat", "lean_back", "touch_back", "stand_beside"),
               "cad/1": ("static/1",)}
    if task not in allowed.get(policy, ()) or (intent is not None and task != "static/1"):
        raise ValueError("Interaction incompatible with environment")
    config = dict(task=task, required=list(REQUIRED), surface="finite/1", template=TEMPLATE,
                  world="furniture metres", load_measurement=False)
    if task == "static/1":
        config.update(contact="StaticVerifier/1", atlas="skin/1", gap_m=GAP, reverse_m=SURFACE_EPS_M,
                      required_support="max(min(3,n),ceil(.15*n))", minimum_load=.01,
                      friction=.5, statics="unit_weight/1", aggregation="ALL")
        if intent is not None:
            doc = declaration(intent)
            if doc["template"] != TEMPLATE:
                raise ValueError("Unverified skin topology")
            config.update(intent_sha256=intent.digest, declaration=doc)
    else:
        config.update(contact="expanded-seat/1" if task == "seat" else "placement-contact/2",
                      window_mm=[-.1, 5.], source="historical", statics=None)
    return config


def missing(reason):
    return dict(status="NOT_CHECKED", reason=reason)


def _edges(face):
    a, b, c = face
    for u, v in ((a, b), (b, c), (c, a)):
        yield min(u, v), max(u, v)


def outward(cad):
    """Require positive signed volume on every connected shell, not just paired edges."""
    if not cad.oriented_closed:
        return False
    links = {}
    for i, face in enumerate(cad.faces):
        for edge in _edges(face):
            links.setdefault(edge, []).append(i)
    remaining = set(range(len(cad.faces)))
    while remaining:
        stack = [remaining.pop()]
        shell = []
        while stack:
            i = stack.pop()
            shell.append(i)
            for edge in _edges(cad.faces[i]):
                for j in links.pop(edge, ()):
                    if j in remaining:
                        remaining.remove(j)
                        stack.append(j)
        a, b, c = cad.vertices[cad.faces[shell]].transpose(1, 0, 2)
        origin = a[0]
        if not np.einsum("ij,ij->", a-origin, np.cross(b-origin, c-origin)) > 0:
            return False
    return True


def measure(vertices, sites, cad, edge):
    validate_relation(edge, getattr(cad, "logical_id", None))
    part, surface, role = (edge[k] for k in ("body_part", "target_surface", "role"))
    ids = sites.get(part)
    if edge["target_object"] == "body":
        return dict(**edge, **missing("internal_not_external"))
    if ids is None or not len(ids):
        return dict(**edge, **missing("unverified_samples"))
    if len(set(ids)) != len(ids) or min(ids) < 0 or max(ids) >= len(vertices):
        raise ValueError("Invalid skin site")
    points = vertices[ids]
    ground = surface == "ground"
    if ground:
        plane = Rectangle(None, 2, cad.ground_z, 1, None)
        hits = [plane.query(p) for p in points]
        triangles = ()
    else:
        if surface not in cad.regions:
            return dict(**edge, **missing("unknown_finite_surface"))
        hits = cad.query(surface, points)
        triangles = cad.triangles(surface)
    if any(h.status != "ok" or not h.normal_valid for h in hits):
        return dict(**edge, status="UNCERTAIN", reason="invalid_surface_normal")
    d = np.array([h.distance for h in hits])
    gap = np.array([h.gap for h in hits])
    if ground:
        # Preserve StaticVerifier's native precision at the closed window boundary.
        gap = points[:, 2] - cad.ground_z
        d = np.abs(gap)
    close = (d <= GAP) & (gap >= -SURFACE_EPS_M)
    count = int(close.sum())
    need = max(min(3, len(ids)), math.ceil(.15*len(ids))) if role in LOAD else 1
    decision = count
    threshold = dict(gap_m=GAP, reverse_m=SURFACE_EPS_M, minimum_count=need)
    ok = count >= need
    if role in ("clearance", "free", "hover", "forbidden"):
        decision = float((gap if ground else d).min())
        threshold = dict(min_gap_m=GAP)
        ok = decision >= GAP
        if role == "forbidden":
            threshold = dict(open_min_m=GAP)
            ok = decision > GAP
    elif role == "proximity":
        decision = float(d.min())
        threshold = dict(open_min_m=.005, closed_max_m=.05)
        ok = .005 < decision <= .05 and gap[d.argmin()] >= 0
    status = "PASS" if ok else "FAIL"
    if role in ("allowed", "unknown"):
        status = "NOT_CHECKED"
    return dict(**edge, status=status, sample_origin="skin/1", reason=None if status == "PASS" else
                "observation_only" if status == "NOT_CHECKED" else "outside_"+role+"_rule",
                sample_count=len(ids), close_count=count, fraction=count/len(ids),
                decision_value=decision, threshold=threshold, display_min_mm=round(float(d.min())*1000, 3),
                triangle_ids=list(triangles), source_faces=sorted({cad.source_face[i] for i in triangles}),
                min_distance_mm=float(d.min()*1000), min_signed_normal_mm=float(gap.min()*1000),
                p50_distance_mm=float(np.median(d)*1000),
                samples=[dict(vertex=int(i), component=h.component, triangle=h.triangle,
                              nearest_m=h.nearest, normal=h.normal, distance_m=h.distance,
                              gap_m=h.gap, close=bool(hit))
                         for i, h, hit in zip(ids, hits, close, strict=True)])


def support_sets(rows, com):
    """A vertex cannot carry a second independent load via an alias or a broader patch."""
    supports = [r for r in rows if r["role"] in LOAD]
    if not supports:
        return missing("no_external_support_declared"), missing("no_support_samples")
    if any(r["status"] != "PASS" for r in supports):
        state = aggregate(r["status"] for r in supports)
        return dict(status=state, reason="declared_support_contact_missing"), missing("missing_groups")
    seen, groups, minima, samples = {}, [], {}, []
    for r in supports:
        part = r["body_part"]
        active = {s["vertex"]: s for s in r["samples"] if s["close"]}
        key = (part, tuple(sorted((i, tuple(s["nearest_m"]), tuple(s["normal"])) for i, s in active.items())))
        if key not in seen:
            if any(s["vertex"] in active for s in samples):
                return dict(status="UNCERTAIN", reason="overlapping_support_sets"), missing("ambiguous_groups")
            seen[key] = f"{len(seen)}:{part}"
            samples.extend(active.values())
            groups.extend([seen[key]]*len(active))
        g = seen[key]
        minima[g] = max(minima.get(g, .01), r.get("minimum_load", .01))
        r["group"] = g
    result = equilibrium(com, [s["nearest_m"] for s in samples], [s["normal"] for s in samples],
                         groups, minima)
    return dict(status="PASS", groups=minima, vertices=[s["vertex"] for s in samples],
                role="external_contact_coverage"), result


def check_geometry(doc, cad):
    if (doc["furniture"] != cad.logical_id or doc["surfaces"] != cad.member_hashes["surfaces"]
            or doc["cad"] != cad.cad_sha256):
        raise ValueError("Task not bound to geometry")
    for edge in doc["relations"]:
        if edge["target_object"] == cad.logical_id and edge["target_surface"] not in cad.regions:
            raise ValueError("Unknown furniture surface")


def check_sites(doc, sites):
    for edge in doc["relations"]:
        if (edge["body_part"] not in sites or
                (edge["target_object"] == "body" and edge["target_surface"] not in sites)):
            raise ValueError("Unknown skin site")


def evaluate(config, body, vertices, joints, cad, compat, checks, *, intent=None):
    from .legacy_contact import placement, expanded
    task = config["task"]
    policy = "cad/1" if task == "static/1" else "expanded/1" if task == "seat" else "placement/1"
    pinned = parameters(policy, task, intent)
    if config != pinned:
        raise ValueError("Changed contact parameters or intent")
    if body.template_sha256 != TEMPLATE:
        raise ValueError("Unverified skin topology")
    if task != "static/1":
        contact = (expanded(vertices, body, cad, compat) if task == "seat" else
                   placement(vertices, body, cad, task, compat, checks))
        coverage = missing("historical_geometry_only")
        if task in ("sit_seat", "lean_back"):
            coverage = dict(status="PASS" if all(x["passed"] for x in contact["sets"]) else "FAIL",
                            role="placement_geometric_requirements", force_verified=False)
        return dict(contact=contact, support=coverage,
                    statics=missing("no_force_contract"))
    sites = skin_sites(body)
    doc = pinned.get("declaration")
    if not doc:
        # Diagnostic only. Minima over the entire CAD cannot authorize a contact.
        distances = {}
        for name in ("pelvis", "left_sole", "right_sole", "left_palm", "right_palm"):
            points = vertices[sites[name]]
            distances[name] = dict(min_ground_m=float(points[:, 2].min())-cad.ground_z,
                                   finite_min_m={k: min(h.distance for h in cad.query(k, points))
                                                 for k in cad.regions})
        return dict(contact=dict(**missing("no_intent"), diagnostics=distances),
                    support=missing("no_intent"), statics=missing("no_intent"))
    check_geometry(doc, cad)
    check_sites(doc, sites)
    rows = [measure(vertices, sites, cad, edge) for edge in doc["relations"]]
    states = [r["status"] for r in rows if r["role"] != "allowed"]
    if not outward(cad):
        contact = dict(status=aggregate([*states, "UNCERTAIN"]), reason="untrusted_orientation", rows=rows)
        return dict(contact=contact, support=missing("invalid_normals"), statics=missing("invalid_normals"))
    status = aggregate(states)
    com = estimated_com(joints)
    support, statics = support_sets(rows, com)
    statics.setdefault("estimated_com_m", com.tolist())
    return dict(contact=dict(status=status, rows=rows), support=support, statics=statics)
