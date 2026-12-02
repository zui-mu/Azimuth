"""Differentiable finite-plane and body terms for the isolated P9A-v2 probe."""

import math

import torch
from torch.nn import functional as F

from .p9a_diff_retarget import BONES, FIT, TORSO, _Energy as _V1Energy, sample_sdf


LOSS = ("cad", "contact", "ground", "sole", "reprojection", "bone",
        "limits", "self", "balance", "pose", "oob")
METRICS = ("lean_deg", "pelvis_z_m", "ground_min_z_m", "ground_penetration_m",
           "min_sdf_m", "max_cad_vertex_penetration_m",
           "max_plane_vertex_penetration_m", "out_of_grid_vertices",
           "contact_lower_m2", "contact_upper_m2", "contact_center_m2",
           "contact_tangent_m2", "self_max_depth_m", "self_witness_count")
SITE_METRICS = ("cover_fraction", "min_d_m", "max_d_m", "lower_m2", "upper_m2",
                "center_m2", "tangent_m2")


def _coordinates(vertices, origin, normal, tangents, halfplanes):
    """Cartesian plane coordinates and metric signed distances to polygon edges."""
    relative = vertices[None] - origin[:, None]
    signed = (relative * normal[:, None]).sum(-1)
    uv = relative @ tangents.transpose(-1, -2)
    edges = uv @ halfplanes[..., :2].transpose(-1, -2) + halfplanes[:, None, :, 2]
    active = (halfplanes[..., :2] != 0).any(-1)
    edge = torch.where(active[:, None], edges, torch.inf).amin(-1)
    return signed, edge


def _inside_weight(edge, width):
    x = (edge / width).clamp(0., 1.)
    return x.square() * (3 - 2*x)


def face_barrier(vertices, origin, normal, tangents, halfplanes, margin, edge_blend):
    """Return per-vertex penalty in m², in-polygon blend and outward signed metres."""
    signed, edge = _coordinates(vertices, origin[None], normal[None],
                                tangents[None], halfplanes[None])
    weight = _inside_weight(edge[0], edge_blend)
    signed = signed[0]
    return weight * F.relu(margin - signed).square(), weight, signed


def plane_terms(vertices, sdf, margin, origin, normal, tangents, halfplanes, contact, ground, *,
                edge, inset, contact_lo, contact_hi, center, center_weight, coverage_lo, coverage_hi,
                barrier_role=None):
    """Resolve all skin against each declared plane and contact against its role plane."""
    signed, edge_dist = _coordinates(vertices, origin, normal, tangents, halfplanes)
    finite_blend = _inside_weight(edge_dist, edge)
    blend = torch.where(ground[:, None], 0., finite_blend)
    # A plane owns its complete projected column. Duplicate contact-site rows on
    # the same geometric plane share the role exemption and its barrier weight.
    target = torch.where(contact if barrier_role is None else barrier_role, contact_lo, margin[None])
    barrier = F.relu(target - signed).square() * blend
    coverage_of_geometry = blend.amax(0)
    cad_squared = (1 - coverage_of_geometry) * F.relu(margin - sdf).square() + barrier.amax(0)
    lower = F.relu(contact_lo - signed).square()
    upper = F.relu(signed - contact_hi).square()
    center_raw = (signed - center).square()
    tangent = F.relu(inset - edge_dist).square()
    tangent = torch.where(ground[:, None], 0., tangent)
    contact_squared = (lower + upper + center_weight * center_raw + tangent) * contact
    coverage = contact & ((edge_dist >= 0) | ground[:, None])
    coverage &= (signed >= coverage_lo) & (signed <= coverage_hi)
    actual_penetration = F.relu(-signed) * (blend > 0)
    outside_skin_penetration = F.relu(-sdf) * (coverage_of_geometry < 1)
    return dict(cad_squared=cad_squared, contact_squared=contact_squared,
                signed=signed, blend=blend, lower=lower, upper=upper,
                center=center_raw, tangent=tangent, coverage=coverage,
                geometric_penetration=actual_penetration.amax(),
                effective_cad_penetration=torch.maximum(actual_penetration.amax(),
                                                        outside_skin_penetration.amax()))


def merge_coincident_roles(origin, normal, tangents, halfplanes, contact, ground, tolerance):
    """Share margins only across repeated rows for the same authored finite patch."""
    geometry = torch.cat((origin, normal, tangents.flatten(1), halfplanes.flatten(1)), -1)
    coincident = ((geometry[:, None] - geometry[None]).abs() <= tolerance).all(-1)
    coincident &= ground[:, None] == ground[None]
    return (coincident.float() @ contact.float()) > 0


def lr_at_step(step, steps, high, low):
    """Continuous cosine cooldown, reaching the declared low rate at the last update."""
    phase = step / max(1, steps - 1)
    return low + (high - low) * (1 + math.cos(math.pi * phase)) / 2


class Energy:
    """Model-independent plane constraints plus the fixed SMPL-X observation schema.

    The injected proxy consumes (vertices, joints) and returns square metres
    and per-region telemetry. The lean monitor returns degrees.
    """

    _vision = _V1Energy._vision
    _limits = _V1Energy._limits

    def __init__(self, inputs, model, sdf, config, variant, proxy, lean, coincident_roles):
        self.inp, self.sdf, self.proxy, self.lean = inputs, sdf, proxy, lean
        self.geo, self.obs, self.prior = (config[key] for key in ("geometry", "observations", "prior"))
        self.v2 = config["v2"]
        self.fields = self.v2["planes"]
        self.ground = inputs["plane_is_ground"]
        self.contacts = inputs["plane_contact_mask"]
        self.role_barrier = coincident_roles
        self.group_count = self.contacts.sum(-1).clamp_min(1)
        self.declared = self.contacts.any(-1)
        self.support = self.contacts[inputs["plane_is_support"]].any(0)
        self.has_support = bool(self.support.any())
        self.has_ground_support = bool((self.declared & self.ground).any())
        self.ground_height = inputs["plane_origin"][self.ground][0, 2]
        labels = model.weights.argmax(1)
        hands = (labels >= 25) | (labels == 20) | (labels == 21)
        self.margin = torch.where(hands, self.geo["hand_margin_m"], self.geo["body_margin_m"])
        count = self.geo["support_directions"]
        phase = torch.arange(count, device=labels.device, dtype=model.template.dtype) * (2 * math.pi / count)
        self.axes = torch.stack((phase.cos(), phase.sin()), -1)
        conf = inputs["confidence"]
        support = (conf > 0).float().mean(0)
        floor = self.obs["view_support_floor"]
        if variant == "full_2d_equal":
            self.weight = (conf > 0).float()
        else:
            self.weight = conf * inputs["loo_reliability"] * (floor + (1-floor) * support)
            if variant == "weak_wrist_2d":
                self.weight[:, [20, 21]] *= self.obs["weak_wrist_factor"]
        self.proximal, self.distal = torch.tensor(BONES, device=labels.device).unbind(1)
        self.obs_vec = inputs["uv"][:, self.distal] - inputs["uv"][:, self.proximal]
        self.bone_weight = torch.minimum(self.weight[:, self.proximal], self.weight[:, self.distal])
        self.bone_weight *= torch.linalg.vector_norm(self.obs_vec, dim=-1) > 1e-6
        self.pose_weight = model.template.new_ones((len(FIT), 3))
        if self.v2["pose"]["drop_spine_swing_prior"]:
            self.pose_weight[[FIT.index(i) for i in TORSO]] = self.pose_weight.new_tensor([0., 1., 0.])

    def _group_average(self, per_vertex):
        return (per_vertex * self.contacts).sum(-1) / self.group_count

    def __call__(self, q, vertices, joints, increments):
        grid, origin, last = self.sdf
        p = self.fields
        scale_sq = self.geo["distance_scale_m"]**2
        sdf = sample_sdf(grid, vertices, origin, last)
        outside = torch.linalg.vector_norm(F.relu(origin-vertices) + F.relu(vertices-last), dim=-1)
        bounds = [self.inp["plane_" + key] for key in ("origin", "normal", "tangents", "uv_limits")]
        finite = plane_terms(
            vertices, sdf, self.margin, *bounds, self.contacts, self.ground,
            edge=p["edge_transition_m"], inset=p["finite_contact_inset_m"],
            contact_lo=p["contact_lo_m"], contact_hi=p["contact_hi_m"],
            center=p["contact_center_m"], center_weight=p["contact_center_weight"],
            coverage_lo=p["coverage_lo_m"], coverage_hi=p["coverage_hi_m"],
            barrier_role=self.role_barrier,
        )
        repulsion = finite["cad_squared"]
        cad = (repulsion.mean() + self.geo["collision_peak_multiplier"] * repulsion.max()) / scale_sq
        site_cost = self._group_average(finite["contact_squared"])
        group = self.declared & ~self.ground
        contact = (site_cost * group).sum() / group.sum().clamp_min(1) / scale_sq
        ground_group = self.declared & self.ground
        sole = (site_cost * ground_group).sum() / ground_group.sum().clamp_min(1) / scale_sq
        lowest = vertices[:, 2].min() - self.ground_height
        floor_cost = F.relu(p["ground_floor_lo_m"] - lowest).square()
        if self.has_ground_support:
            floor_cost = floor_cost + F.relu(lowest - p["ground_floor_hi_m"]).square()
        ground = floor_cost / scale_sq
        reprojection, bone = self._vision(joints)
        proxy, evidence = self.proxy(vertices, joints)
        if self.has_support:
            boundary = (vertices[self.support, :2] @ self.axes.T).amax(0)
            com = vertices[:, :2].mean(0) @ self.axes.T
            balance = F.relu(self.geo["support_inset_m"] - boundary + com).square().mean() / scale_sq
        else:
            balance = vertices.new_zeros(())
        pose = ((self.pose_weight * increments.square()).mean() + self.prior["axis_twist_weight"] *
                q[list(TORSO), 1].square().mean()) / math.radians(self.prior["neutral_pose_scale_deg"])**2
        oob = (outside.square().mean() + outside.square().max()) / scale_sq
        loss = torch.stack((cad, contact, ground, sole, reprojection, bone, self._limits(q, joints),
                            proxy / scale_sq, balance, pose, oob))
        with torch.no_grad():
            contact_components = torch.stack([self._group_average(finite[key])
                                                for key in ("lower", "upper", "center", "tangent")])
            aggregate = contact_components.sum(1) / self.declared.sum().clamp_min(1)
            lean = self.lean(joints)
            if not isinstance(lean, torch.Tensor):
                lean = joints.new_tensor(lean)
            metrics = torch.cat((torch.stack((
                lean, joints[0, 2], lowest, F.relu(-lowest), sdf.min(),
                finite["effective_cad_penetration"], finite["geometric_penetration"],
                (outside > 0).sum().to(vertices.dtype),
            )), aggregate, torch.stack((evidence["peak_m"].amax(),
                                        evidence["counts"].sum().to(vertices.dtype)))))
            site_signed = finite["signed"]
            site_lo = torch.where(self.contacts, site_signed, torch.inf).amin(-1)
            site_hi = torch.where(self.contacts, site_signed, -torch.inf).amax(-1)
            site_metrics = torch.cat((torch.stack((
                finite["coverage"].sum(-1) / self.group_count,
                torch.where(self.declared, site_lo, 0.), torch.where(self.declared, site_hi, 0.),
            )), contact_components)).T
            proxy_metrics = torch.stack((evidence["peak_m"], evidence["excess_m"],
                                         evidence["counts"].to(vertices.dtype)), -1)
        return loss, metrics, site_metrics, proxy_metrics
