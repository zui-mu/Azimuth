"""P9A-v3A-r2 CAD factor with a full SDF term and an additive one-way barrier."""

import torch
from torch.nn import functional as F

from .p9a_diff_retarget import sample_sdf
from .p9a_v3a_energy import (
    _FactorialEnergy,
    _build_v2_energy,
    build_energy as _build_previous_energy,
    finite_segments,
)


BARRIER_WEIGHT = 2.
PAD_EXTRA_M = .0005
TAPER_WIDTH_M = .004
AUDIT_BEHIND_M = .010
AUDIT_SURFACE_BAND_M = .0001
CAD_AUDIT_COLUMNS = (
    "sdf_mean_m2", "sdf_max_m2", "barrier_mean_m2", "barrier_max_m2",
    "max_sdf_penetration_m", "max_plane_penetration_m", "active_distal_vertices",
    "outside_active_distal_vertices", "taper_active_distal_vertices",
    "approx_edge_underside_visit_vertices",
)


def _plane_distances(vertices, origin, normal, tangents, halfplanes, segments):
    relative = vertices[None] - origin[:, None]
    signed = (relative * normal[:, None]).sum(-1)
    uv = relative @ tangents.transpose(-1, -2)
    edges = uv @ halfplanes[..., :2].transpose(-1, -2) + halfplanes[:, None, :, 2]
    active_edges = halfplanes[..., :2].ne(0).any(-1)
    inside_edge = torch.where(active_edges[:, None], edges, torch.inf).amin(-1)
    a, b, valid = segments
    segment = b-a
    delta = uv[:, :, None] - a[:, None]
    length_sq = segment.square().sum(-1)
    along = ((delta * segment[:, None]).sum(-1)
             / torch.where(length_sq > 0, length_sq, 1.)[:, None]).clamp(0., 1.)
    distance = torch.linalg.vector_norm(delta - along[..., None] * segment[:, None], dim=-1)
    nearest = torch.where(valid[:, None], distance, torch.inf).amin(-1)
    return signed, torch.where(inside_edge >= 0, 0., nearest), inside_edge


def _declaration_count(origin, normal, tangents, halfplanes, chain, ground):
    rows = torch.cat((origin, normal, tangents.flatten(1), halfplanes.flatten(1)), dim=-1)
    repeats = (rows[:, None] == rows[None]).all(-1)
    active = chain.any(-1) & ~ground
    canonical = active & ~(repeats.tril(-1) & active[None]).any(-1)
    return canonical.sum()


def cad_contributions(vertices, sdf, margin, origin, normal, tangents, halfplanes,
                      chain, declared, ground, *, contact_floor_m, segments=None,
                      declaration_count=None):
    """Return per-vertex SDF, additive barrier and sum in square metres.

    The finite polygon's exterior distance drives a unit plateau through
    margin + 0.5 mm, followed by a 4 mm cubic taper. Original distal masks
    restrict the barrier. The SDF hinge is unmasked and charged exactly once.
    """
    if segments is None:
        segments = finite_segments(halfplanes)
    if declaration_count is None:
        declaration_count = _declaration_count(origin, normal, tangents, halfplanes, chain, ground)
    signed, r_out, inside_edge = _plane_distances(vertices, origin, normal, tangents, halfplanes, segments)
    pad = margin + PAD_EXTRA_M
    taper = ((r_out-pad) / TAPER_WIDTH_M).clamp(0., 1.)
    plateau = (1-taper).square() * (1+2*taper)
    use = chain & ~ground[:, None]
    weight = plateau * use
    legacy_floor = torch.where(declared, contact_floor_m, margin)
    barrier_floor = torch.maximum(legacy_floor, margin)
    per_declaration = BARRIER_WEIGHT * weight * F.relu(barrier_floor-signed).square()
    # Max is idempotent for repeated declarations, including coincident role rows.
    barrier = per_declaration.amax(0)
    sdf_loss = F.relu(margin - sdf).square()
    depth = F.relu(-sdf).amax()
    plane_depth = (F.relu(-signed) * (weight > 0)).amax()
    return dict(
        sdf_m2=sdf_loss, barrier_m2=barrier, total_m2=sdf_loss+barrier,
        effective_penetration_m=depth, sdf_penetration_m=depth, plane_penetration_m=plane_depth,
        blend=weight, signed_m=signed, r_out_m=r_out, barrier_by_declaration_m2=per_declaration,
        inside_edge_m=inside_edge, sdf_value_m=sdf,
        declaration_count=declaration_count,
    )


@torch.no_grad()
def cad_audit_row(terms, *, edge_band_m):
    """Produce one detached, on-device row from the evaluated CAD terms.

    The underside count is an approximate near-surface visit on the back
    side of a declared patch, not a classification of the closest CAD face.
    """
    sdf, barrier = terms["sdf_m2"], terms["barrier_m2"]
    weight = terms["blend"]
    active = weight > 0
    edge = terms["inside_edge_m"]
    near_back_edge = (active & (edge >= 0) & (edge <= edge_band_m)
                      & (terms["signed_m"] <= -AUDIT_BEHIND_M)
                      & (terms["sdf_value_m"].abs() <= AUDIT_SURFACE_BAND_M)[None])
    counts = ((mask.any(0).sum().to(sdf.dtype))
              for mask in (active, active & (terms["r_out_m"] > 0),
                           active & (weight < 1), near_back_edge))
    return torch.stack((
        sdf.mean(), sdf.max(), barrier.mean(), barrier.max(),
        terms["sdf_penetration_m"], terms["plane_penetration_m"], *counts,
    ))


class _AdditiveEnergy(_FactorialEnergy):
    """Swap the v3A CAD term while inheriting its D1 and trace semantics."""

    def __init__(self, baseline, body, cell):
        super().__init__(baseline, body, cell)
        self.cad_segments = self.segments if cell[1] else finite_segments(self.bounds[-1])
        self.declaration_count = _declaration_count(*self.bounds, self.chain_mask, baseline.ground)
        self.audit_trace = None

    def cad_terms(self, vertices):
        base = self.baseline
        field, origin, last = base.sdf
        sdf = sample_sdf(field, vertices, origin, last)
        terms = cad_contributions(
            vertices, sdf, base.margin, *self.bounds, self.chain_mask, base.role_barrier, base.ground,
            contact_floor_m=base.fields["contact_lo_m"], segments=self.cad_segments,
            declaration_count=self.declaration_count,
        )
        if self.audit_trace is not None:
            self.audit_trace.append(cad_audit_row(terms, edge_band_m=base.fields["edge_transition_m"]))
        return terms


def build_energy(body, sdf, inputs, config, variant, cell):
    """Choose the r2 CAD factor only for cells with the CAD flag set."""
    if cell in ((0, 0), (0, 1)):
        return _build_previous_energy(body, sdf, inputs, config, variant, cell)
    if cell not in ((1, 0), (1, 1)):
        raise ValueError("An r2 factor cell must be a pair of binary flags.")
    baseline = _build_v2_energy(body, sdf, inputs, config, variant)
    return _AdditiveEnergy(baseline, body, cell)
