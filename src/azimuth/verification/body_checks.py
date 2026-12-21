"""Additional mandatory checks for the opt-in body/1 scope."""
from time import perf_counter

import torch

from azimuth.human.ownership import attribution
from azimuth.human.skeleton import JOINT_NAMES
from . import joint_limits as jl
from . import self_collision as sc
from .policies import SURFACE_EPS_M


def parameters(policy, environment):
    if policy is None:
        return None
    if policy != "body/1":
        raise ValueError("Unknown body policy")
    required = ["self_intersection", "joint_limits"]
    if environment == "placement/1":
        required.append("placement_pairs")
    return dict(version=policy, required=required,
                template=jl.TEMPLATE, limits=jl.TABLE, placement_margin_deg=jl.MARGIN_DEG,
                placement_sat_m=1e-8, strict_segment_m=SURFACE_EPS_M, interior_barycentric_gt=1e-10,
                adjacency="share any vertex", intrinsic="rest-shape or neutral eye interface/1",
                placement="37 pairs and native component bounds veto only for placement/1",
                general="StaticVerifier joint_prior/1 and strict distant crossings",
                unresolved="UNCERTAIN, no opt-in toe, fold or thigh exemption")


def evaluate(body, vertices, q, binding, policy):
    weights = body.weights.detach().numpy()
    labels, groups, attribution_record = attribution(weights, body.faces)
    counts = sc.placement_counts(vertices, body.faces, groups)
    count = sum(counts.values())
    placement = policy == "placement/1"
    legacy = dict(by_pair=counts, total_pairs=count, veto=placement,
                  status="FAIL" if count else "PASS",
                  reason="placement_self_intersection" if count else None)
    checks = {"placement_pairs": legacy} if placement else {}
    if binding is None:
        checks["joint_limits"] = dict(status="NOT_CHECKED", reason="missing_limits")
    else:
        bounds = jl.load(binding, body)
        ranges = jl.placement(q, bounds)
        try:
            prior = jl.prior(q)
        except (ImportError, OSError):
            prior = dict(status="NOT_CHECKED", reason="missing_prior_dependency")
        selected = ranges if placement else prior
        checks["joint_limits"] = dict(
            status=selected["status"], reason="joint_violation" if selected.get("violations") else selected.get("reason"),
            policy="placement/1" if placement else "static_prior/1",
            table_id=binding.logical_id, version=binding.version, sha256=binding.digest,
            names=JOINT_NAMES, components="native axis-angle XYZ rad -> deg",
            placement=ranges, static_prior=prior)
    try:
        # Undoing the root after float32 skinning cannot restore lost low bits.
        zero = torch.zeros(3, dtype=torch.float32)
        reference, _ = body(torch.zeros(55, 3, dtype=torch.float32), zero)
        local = torch.from_numpy(q.copy())
        local[0].zero_()
        posed = bool(local.any())
        start = perf_counter()
        intrinsic = body(local, zero)[0] if posed else reference
        elapsed = (perf_counter() - start) * 1000 if posed else 0.
        checks["self_intersection"] = sc.analyze(
            intrinsic.numpy(), reference.numpy(), body.faces, weights, labels, local.numpy())
        checks["self_intersection"].update(space="zero_root_and_translation/1",
                                           intrinsic_forward_ms=elapsed)
    except (ImportError, OSError):
        checks["self_intersection"] = dict(status="NOT_CHECKED", reason="missing_geometry_dependency")
    except (RuntimeError, FloatingPointError):
        checks["self_intersection"] = dict(status="UNCERTAIN", reason="geometry_failure")
    checks["self_intersection"]["regions"] = attribution_record
    if not placement:
        checks["self_intersection"]["placement_diagnostic"] = legacy
    return checks
