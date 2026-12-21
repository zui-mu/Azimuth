"""Independent environment verification with an optional body scope."""
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from azimuth.core.intent_record import BoundIntent
from azimuth.core.math import box_signed_distance
from azimuth.furniture.geometry import load_furniture
from azimuth.human.body import BodyModel
from azimuth.human.pose import BodyPose
from azimuth.human.serialization import load_pose_archive
from .mesh import assess_mesh, component_metrics
from .rules import clear, seat_gap, supported
from .policies import PENDING, SCHEMA, SURFACE_EPS_M, aggregate, strategy


# No historical or caller-provided graph is registered for full certification.
APPROVED_TASKS = frozenset()


@dataclass(frozen=True)
class Binding:
    logical_id: str
    version: str
    path: Path
    digest: str


@dataclass(frozen=True)
class Request:
    pose: Path | BodyPose
    template: Binding
    furniture_id: str
    version: str
    members: dict
    policy: str
    body_policy: str | None = None
    limits: Binding | None = None
    interaction_policy: str | None = None
    intent: BoundIntent | None = None


def body_parameters(name, policy):
    if name is not None:
        from .body_checks import parameters
        return parameters(name, policy)
    return None


def verdict(policy, checks, *, body_policy=None):
    required = strategy(policy)["required"]
    if body_policy is not None:
        required += body_parameters(body_policy, policy)["required"]
    return _aggregate(required, checks)


def _aggregate(required, checks):
    if not required:
        raise ValueError("No mandatory checks")
    return aggregate(checks.get(k, {}).get("status", "NOT_CHECKED") for k in required)


def measure(raw, value, limit, passed, reason):
    return dict(status="PASS" if passed else "FAIL", raw=raw, decision_value=value,
                display=round(value, 3) if isinstance(value, float) else value,
                threshold=limit, reason=None if passed else reason)


def ground(lowest_m, floor_m, policy):
    if not np.isfinite([lowest_m, floor_m]).all():
        raise ValueError("Nonfinite height")
    gap = float(lowest_m) - float(floor_m)
    depth = max(0., -gap*1000)
    limit = strategy(policy)["ground_mm"]
    decision = round(depth, 3) if policy == "placement/1" else depth
    ok = gap >= -SURFACE_EPS_M if policy == "cad/1" else decision <= limit
    return measure(dict(min_z_m=float(lowest_m), floor_z_m=floor_m, gap_mm=1000*gap,
                        penetration_mm=depth), decision, dict(max_mm=limit), ok, "ground_penetration")


def _certificate(policy, checks, *, interruption=None, body_policy=None, interaction=None):
    params = strategy(policy)
    extra = body_parameters(body_policy, policy)
    if extra:
        params["body"] = extra
        params["required"] += extra["required"]
    if interaction:
        from .contact import REQUIRED
        if not extra:
            raise ValueError("Interaction requires body/1")
        params["interaction"] = interaction
        params["required"] += list(REQUIRED)
    items = dict(checks)
    for k in params["required"]:
        items.setdefault(k, dict(status="NOT_CHECKED", reason=interruption or "missing_result"))
    for k in PENDING:
        items.setdefault(k, dict(status="NOT_CHECKED", reason="pending_scope" if extra else "not_implemented_in_E1"))
    result = dict(schema=SCHEMA, verifier="azimuth.verification.environment/1",
                utc=datetime.now(timezone.utc).isoformat(), policy=policy, parameters=params,
                parameters_sha256=sha256(json.dumps(params, sort_keys=True).encode()).hexdigest(),
                policy_status=verdict(policy, items, body_policy=body_policy), full_physics_certified=False,
                scope="original CAD + ground" if policy == "cad/1" else "proxy boxes + ground",
                executed=[k for k, v in items.items() if v["status"] != "NOT_CHECKED"],
                missing_evidence=[k for k, v in items.items() if v["status"] in ("NOT_CHECKED", "UNCERTAIN")],
                failed=[k for k, v in items.items() if v["status"] == "FAIL"], checks=items)
    if extra:
        result.update(schema="azimuth.verification/2", verifier="azimuth.verification.environment/2",
                      environment_status=verdict(policy, items), body_policy=body_policy,
                      scope=result["scope"] + " + body/1",
                      body_status=_aggregate(extra["required"], items),
                      uncertain=[k for k, v in items.items() if v["status"] == "UNCERTAIN"],
                      not_checked=[k for k, v in items.items() if v["status"] == "NOT_CHECKED"])
    if interaction:
        from .contact import REQUIRED
        combined = _aggregate(params["required"], items)
        result.update(schema="azimuth.verification/3", verifier="azimuth.verification.environment/3",
                      scope=result["scope"] + " + " + interaction["task"],
                      interaction_status=_aggregate(REQUIRED, items), policy_status=combined,
                      certification_scope="independent replay")
        # A submitted file and its own checksum do not constitute authorization.
        declaration = interaction.get("declaration", {})
        approved = (interaction["task"] == "static/1" and policy == "cad/1"
                    and declaration.get("source") in ("user", "task")
                    and interaction.get("intent_sha256") in APPROVED_TASKS)
        result.update(full_physics_certified=approved and combined == "PASS" and not interruption,
                      certification_basis="registered_task" if approved else "no_registered_full_task")
    return result


def interrupted(policy, code, detail, *, body_policy=None, interaction_policy=None):
    """No measurements from an interrupted request may count as a pass."""
    interaction = dict(task=interaction_policy) if interaction_policy and body_policy else None
    result = _certificate(policy, {}, interruption=code, body_policy=body_policy, interaction=interaction)
    result["error"] = dict(kind=code, detail=detail)
    return result


def digest(array):
    return sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def decode(pose):
    if isinstance(pose, BodyPose):
        q, t = pose.to_arrays()
        state = BodyPose(q, t)
        q, t = state.to_arrays()
        archive = None
    else:
        path = Path(pose)
        if not path.is_file():
            raise FileNotFoundError("pose")
        archive = sha256(path.read_bytes()).hexdigest()
        fields = np.load(path, allow_pickle=False)
        if not isinstance(fields, np.lib.npyio.NpzFile):
            raise ValueError("Expected NPZ pose container")
        with fields:
            if len(fields.files) != 13:
                raise ValueError("Expected exactly 13 pose fields")
        q, t = load_pose_archive(path).as_body_pose().to_arrays()
        if sha256(path.read_bytes()).hexdigest() != archive:
            raise ValueError("Changed pose")
    return q, t, dict(archive_sha256=archive, native_q_sha256=digest(q), transl_sha256=digest(t),
                      rotations="native axis-angle rad [55,3]", transl="native XYZ m [3]",
                      betas="neutral zero", flat_hand_mean=True, use_pca=False)


@contextmanager
def cpu_threads(count):
    old = torch.get_num_threads()
    try:
        torch.set_num_threads(count)
        with torch.no_grad():
            yield
    finally:
        torch.set_num_threads(old)


def boxes(vertices, body, furniture, policy):
    chair = furniture.chair
    components = chair["collision_boxes"]
    limits = strategy(policy)
    if policy == "expanded/1":
        metrics = assess_mesh(vertices, body.faces, chair, body.template)
    else:
        metrics = component_metrics(vertices, body.faces, components, enclosure=False)
    counts = metrics["intersecting_triangles_by_component"]
    depths = metrics["sampled_penetration_mm_by_component"]
    judged = {k: round(x, 3) for k, x in depths.items()} if policy == "placement/1" else depths
    checks = dict(
        triangles=measure(counts, sum(counts.values()), dict(max_hits=0, inset_mm=limits["inset_mm"]),
                          not any(counts.values()), "component_intersection"),
        samples=measure(depths, max(judged.values()), dict(max_mm=limits["samples_mm"]),
                        max(judged.values()) <= limits["samples_mm"], "sampled_penetration"))
    checks["samples"]["decision_by_component_mm"] = judged
    if policy == "expanded/1":
        names = metrics["components_enclosed_by_human_mesh"]
        checks["enclosure"] = measure(names, len(names), dict(max_count=0, winding_abs_gte=.5),
                                      not names, "enclosed_box")
        compatibility = dict(final=metrics, collision_free=clear(metrics),
                             seat_supported=supported(metrics), seat_gap_mm=seat_gap(metrics),
                             seat_window_mm=limits["seat_window_mm"])
    else:
        closest = min(float(box_signed_distance(vertices, b).min()) for b in components)*1000
        compatibility = dict(nearest_raw_mm=closest, nearest_gap_mm=round(closest, 3),
                             enclosure="NOT_CHECKED", thresholds="placement-thresholds/1")
    return checks, compatibility


def verify(request):
    """Consume explicit bindings supplied by the asset-owning layer. No cached geometry."""
    start = perf_counter()
    policy = request.policy
    params = strategy(policy)
    body_parameters(request.body_policy, policy)
    if request.limits is not None and request.body_policy is None:
        raise ValueError("Limits require an explicit body policy")
    interaction = None
    if request.interaction_policy is not None:
        from . import contact
        if not request.body_policy:
            raise ValueError("Interaction requires body/1")
        interaction = contact.parameters(policy, request.interaction_policy, request.intent)
    elif request.intent is not None:
        raise ValueError("Missing interaction policy")
    if request.intent is not None:
        pin = request.intent
        if (pin.furniture != request.furniture_id or pin.template != request.template.digest
                or set(request.members) != {"cad_mesh", "surfaces"}
                or pin.cad != request.members["cad_mesh"][1] or pin.surfaces != request.members["surfaces"][1]):
            raise ValueError("Request and task identity mismatch")
    q, t, pose = decode(request.pose)
    template = request.template
    if not template.logical_id or not template.version or not template.digest:
        raise ValueError("Missing template identity")
    if not Path(template.path).is_file():
        raise FileNotFoundError("template")
    with cpu_threads(params["threads"]):
        body = BodyModel(template.path, expected_sha256=template.digest)
        keys = ({"cad_mesh", "surfaces"} if policy == "cad/1" else
                {"cad_mesh", "collision_contract", "collision_regions"})
        if set(request.members) != keys:
            raise ValueError("Incompatible policy and furniture representation")
        if any(not Path(path).is_file() for path, _ in request.members.values()):
            raise FileNotFoundError("furniture member")
        furniture = load_furniture(request.furniture_id, request.version, request.members)
        if request.intent is not None:
            contact.check_geometry(interaction["declaration"], furniture)
            contact.check_sites(interaction["declaration"], contact.skin_sites(body))
        vertices, joints = body(torch.from_numpy(q), torch.from_numpy(t))
        vertices, joints = vertices.numpy(), joints.numpy()
        if (vertices.shape != (10475, 3) or joints.shape != (55, 3)
                or not np.isfinite(vertices).all() or not np.isfinite(joints).all()):
            raise FloatingPointError("Invalid body forward")
        checks = {"ground": ground(vertices[:, 2].min(), furniture.ground_z, policy)}
        compatibility = {}
        if policy == "cad/1":
            try:
                from .cad import check_meshes
                cad = check_meshes(vertices, body.faces, furniture)
            except (ImportError, OSError):
                checks["cad"] = dict(status="NOT_CHECKED", reason="missing_cad_dependency")
            except (RuntimeError, FloatingPointError):
                checks["cad"] = dict(status="UNCERTAIN", reason="cad_numerical_failure")
            else:
                status = cad["status"].upper()
                reason = {"FAIL": "intersection_or_containment", "UNCERTAIN": "insufficient_closure"}
                checks["cad"] = dict(status=status, raw=cad, threshold=params["cad"],
                                     reason=reason.get(status))
        else:
            component_checks, compatibility = boxes(vertices, body, furniture, policy)
            checks.update(component_checks)
        if request.body_policy is not None:
            from .body_checks import evaluate
            checks.update(evaluate(body, vertices, q, request.limits, policy))
        if interaction:
            checks.update(contact.evaluate(interaction, body, vertices, joints, furniture, compatibility, checks,
                                           intent=request.intent))
    result = _certificate(policy, checks, body_policy=request.body_policy, interaction=interaction)
    result.update(pose=pose, compatibility=compatibility,
                  template=dict(logical_id=template.logical_id, version=template.version,
                                sha256=body.template_sha256, vertices=10475, joints=55,
                                faces=len(body.faces), topology_sha256=digest(body.faces),
                                parents_sha256=digest(np.asarray(body.parents, dtype="<i8"))),
                  furniture=dict(logical_id=furniture.logical_id, version=furniture.version,
                                 units=furniture.units, frame=furniture.frame, ground_z_m=furniture.ground_z,
                                 mesh_sha256=furniture.mesh_sha256, member_sha256=furniture.member_hashes,
                                 oriented_closed=furniture.oriented_closed),
                  geometry=dict(vertices_sha256=digest(vertices), joints_sha256=digest(joints),
                                dtype=str(vertices.dtype), units="m"),
                  seconds=perf_counter()-start)
    return result
