"""Independent P9A-v3A CAD and contact factors on the frozen v2 energy."""

import torch
from torch.nn import functional as F

from .p9a_diff_retarget import sample_sdf
from .p9a_v2_energy import LOSS, METRICS, SITE_METRICS, _coordinates, _inside_weight
from .p9a_v2_gpu import build_energy as _build_v2_energy


# SMPL-X distal chains, identified solely by dominant skinning joint. A site
# activates a chain only through its own declared skin samples on that face.
DISTAL_BONES = ((20, *range(25, 40)), (21, *range(40, 55)), (7, 10), (8, 11))


def terminal_chain_mask(weights, contact, ground):
    """Expand each finite site's declared skin only along its own distal chains."""
    labels = weights.argmax(-1)
    chains = torch.stack([torch.isin(labels, labels.new_tensor(bones)) for bones in DISTAL_BONES])
    active = (contact[:, None] & chains[None]).any(-1)
    expanded = (active[..., None] & chains[None]).any(1)
    return (contact | expanded) & ~ground[:, None]


def cad_contributions(vertices, sdf, margin, origin, normal, tangents, halfplanes,
                      chain, declared, ground, *, edge_blend_m, contact_floor_m):
    """Per-vertex squared metres, separately for the finite plane and true CAD SDF.

    For each eligible projected chain vertex, the v2 edge ramp blends a one-way
    signed normal hinge and the original SDF hinge. For every other vertex the
    blend is zero, including points on the exterior side of any polygon edge.
    """
    signed, edge = _coordinates(vertices, origin, normal, tangents, halfplanes)
    blend = _inside_weight(edge, edge_blend_m) * (chain & ~ground[:, None])
    target = torch.where(declared, contact_floor_m, margin[None])
    barrier = (blend * F.relu(target-signed).square()).amax(0)
    remaining = 1 - blend.amax(0)
    sdf_loss = remaining * F.relu(margin-sdf).square()
    plane_penetration = (F.relu(-signed) * (blend > 0)).amax()
    sdf_penetration = (F.relu(-sdf) * (remaining > 0)).amax()
    return dict(barrier_m2=barrier, sdf_m2=sdf_loss, total_m2=barrier+sdf_loss, blend=blend,
                signed_m=signed, plane_penetration_m=plane_penetration,
                effective_penetration_m=torch.maximum(plane_penetration, sdf_penetration))


def finite_segments(halfplanes):
    """Clip each normalized polygon edge line by all its halfspaces once."""
    normal, offset = halfplanes[..., :2], halfplanes[..., 2]
    base = -offset[..., None] * normal
    along = torch.stack((-normal[..., 1], normal[..., 0]), -1)
    slopes = along @ normal.transpose(-1, -2)
    bias = base @ normal.transpose(-1, -2) + offset[:, None]
    # Resolve numerical parallelism using the input dtype's machine precision.
    tiny = torch.finfo(halfplanes.dtype).eps
    plus, minus = slopes > tiny, slopes < -tiny
    intersection = -bias / torch.where(plus | minus, slopes, 1.)
    low = torch.where(plus, intersection, -torch.inf).amax(-1)
    high = torch.where(minus, intersection, torch.inf).amin(-1)
    consistent = ((plus | minus) | (bias >= -tiny)).all(-1)
    valid = normal.ne(0).any(-1) & low.isfinite() & high.isfinite() & (high >= low) & consistent
    a = base + torch.where(valid, low, 0.)[..., None] * along
    b = base + torch.where(valid, high, 0.)[..., None] * along
    return a, b, valid


def d1_required_count(sample_count, support):
    """Frozen D1 requires one touch hit or max(min(3,N), ceil(0.15*N)) supports."""
    support_count = torch.maximum(sample_count.clamp(max=3), (3*sample_count+19)//20)
    return torch.where(support, support_count, sample_count.clamp(max=1))


def coverage_contact_terms(vertices, origin, normal, tangents, halfplanes, contact, support, *,
                           max_gap_m, side_tol_m, segments=None):
    """Differentiable D1-cardinality deficit to a finite convex planar region.

    Use true Euclidean point-to-region distance, including edge/corner hits.
    Each vertex costs relu(distance-gap)^2 + relu(-eps-signed)^2. The
    required-th smallest cost gives the site pull; stable sorting breaks ties
    by vertex index. At least the required count must be valid to yield zero.
    """
    signed, edge = _coordinates(vertices, origin, normal, tangents, halfplanes)
    uv = (vertices[None] - origin[:, None]) @ tangents.transpose(-1, -2)
    a, b, valid_segment = finite_segments(halfplanes) if segments is None else segments
    segment = b-a
    from_a = uv[:, :, None] - a[:, None]
    length_sq = segment.square().sum(-1)
    parameter = ((from_a * segment[:, None]).sum(-1)
                 / torch.where(length_sq > 0, length_sq, 1.)[:, None]).clamp(0., 1.)
    residual = from_a - parameter[..., None] * segment[:, None]
    to_edge = torch.linalg.vector_norm(residual, dim=-1)
    nearest_edge = torch.where(valid_segment[:, None], to_edge, torch.inf).amin(-1)
    in_plane = torch.where(edge >= 0, 0., nearest_edge)
    distance = torch.linalg.vector_norm(torch.stack((signed, in_plane), -1), dim=-1)
    gap = torch.as_tensor(max_gap_m, device=vertices.device, dtype=vertices.dtype).reshape(-1, 1)
    close = contact & (distance <= gap) & (signed >= -side_tol_m)
    required = d1_required_count(contact.sum(-1), support)
    per_vertex = F.relu(distance-gap).square() + F.relu(-side_tol_m-signed).square()
    ordered = torch.sort(torch.where(contact, per_vertex, torch.inf), dim=-1, stable=True).values
    kth = ordered.gather(1, (required-1).clamp_min(0)[:, None]).squeeze(1)
    pull = torch.where(required > 0, kth, 0.)
    return dict(pull_m2=pull, close_count=close.sum(-1), required=required,
                distance_m=distance, signed_m=signed, inside_edge_m=edge, valid=close)


def build_energy(body, sdf, inputs, config, variant, cell):
    """Get the exact v2 energy for (0,0), otherwise replace only the selected factors."""
    if cell not in ((0, 0), (1, 0), (0, 1), (1, 1)):
        raise ValueError("A v3A factor cell must be a pair of binary flags.")
    baseline = _build_v2_energy(body, sdf, inputs, config, variant)
    return _FactorialEnergy(baseline, body, cell) if any(cell) else baseline


class _FactorialEnergy:
    """Reuse all v2 terms, replacing only CAD and/or the geometry-driven contact pull."""

    def __init__(self, baseline, body, cell):
        self.baseline = baseline
        self.proxy = baseline.proxy
        self.cell = cell
        self.bounds = [baseline.inp["plane_" + field]
                       for field in ("origin", "normal", "tangents", "uv_limits")]
        if cell[0]:
            self.chain_mask = terminal_chain_mask(body.weights, baseline.role_barrier, baseline.ground)
        if cell[1]:
            self.segments = finite_segments(self.bounds[-1])

    def cad_terms(self, vertices):
        """Use the same CUDA/CPU differentiable CAD objective as the selected cell."""
        base = self.baseline
        field, origin, last = base.sdf
        return cad_contributions(
            vertices, sample_sdf(field, vertices, origin, last), base.margin, *self.bounds,
            self.chain_mask, base.role_barrier, base.ground,
            edge_blend_m=base.fields["edge_transition_m"], contact_floor_m=base.fields["contact_lo_m"],
        )

    def contact_terms(self, vertices):
        """Return separate inward recovery, legacy outward and legacy tangential terms."""
        base = self.baseline
        p = base.fields
        terms = coverage_contact_terms(
            vertices, *self.bounds, base.contacts, base.inp["plane_is_support"],
            max_gap_m=p["coverage_hi_m"], side_tol_m=-p["coverage_lo_m"], segments=self.segments,
        )
        lower = base._group_average(F.relu(p["contact_lo_m"]-terms["signed_m"]).square())
        inset = F.relu(p["finite_contact_inset_m"]-terms["inside_edge_m"]).square()
        tangent = base._group_average(torch.where(base.ground[:, None], 0., inset))
        return dict(terms, lower_m2=lower, tangent_m2=tangent,
                    total_m2=lower+tangent+terms["pull_m2"])

    def __call__(self, q, vertices, joints, increments):
        base = self.baseline
        cost, metrics, sites, proxy = base(q, vertices, joints, increments)
        cost, metrics, sites = cost.clone(), metrics.clone(), sites.clone()
        scale_sq = base.geo["distance_scale_m"]**2
        if self.cell[0]:
            terms = self.cad_terms(vertices)
            repulsion = terms["total_m2"]
            cost[LOSS.index("cad")] = (repulsion.mean()
                                       + base.geo["collision_peak_multiplier"]*repulsion.max()) / scale_sq
            metrics[METRICS.index("max_cad_vertex_penetration_m")] = terms["effective_penetration_m"].detach()
            metrics[METRICS.index("max_plane_vertex_penetration_m")] = terms["plane_penetration_m"].detach()
        if self.cell[1]:
            terms = self.contact_terms(vertices)
            for name, mask in (("contact", ~base.ground), ("sole", base.ground)):
                groups = base.declared & mask
                cost[LOSS.index(name)] = (terms["total_m2"]*groups).sum() / groups.sum().clamp_min(1) / scale_sq
            sites[:, SITE_METRICS.index("cover_fraction")] = terms["close_count"] / base.group_count
            # Keep the v2 trace schema. The upper slot now denotes the
            # cardinality deficit pull and the deleted centering is zero.
            sites[:, SITE_METRICS.index("upper_m2")] = terms["pull_m2"].detach()
            sites[:, SITE_METRICS.index("center_m2")] = 0.
            metrics[METRICS.index("contact_upper_m2")] = (terms["pull_m2"].sum()
                                                          / base.declared.sum().clamp_min(1)).detach()
            metrics[METRICS.index("contact_center_m2")] = 0.
        return cost, metrics, sites, proxy
