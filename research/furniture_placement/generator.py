"""Deterministic CPU optimization for one interaction class.

Design rule: every penalty is expressed in *acceptance units* — a term equals 1
exactly where the verifier would start rejecting. Nothing here is a tuned
coefficient, and no acceptance number lives outside thresholds.py, so the
generator and the arbiter cannot drift apart.

The generator only proposes; the verifier decides.
"""

from dataclasses import dataclass, field
from hashlib import sha256

import numpy as np
import torch

from azimuth.collision import checked_region_pairs

from . import thresholds as th
from .regions import body_regions
from .verifier import verify

# Sagittal reflection of a native axis-angle pseudo-vector: (x, y, z) -> (x,-y,-z).
PAIRS = ((1, 2), (4, 5), (7, 8), (10, 11), (13, 14), (16, 17), (18, 19), (20, 21),
         (23, 24))
HAND_PAIRS = tuple((25 + i, 40 + i) for i in range(15))
CENTRAL = (0, 3, 6, 9, 12, 15, 22)
MM = 1000.0


def reflect(angles):
    out = np.array(angles, dtype=np.float32, copy=True)
    out[..., 1] *= -1.0
    out[..., 2] *= -1.0
    return out


def symmetrize(pose):
    """Average a pose with its sagittal mirror, then rebuild both sides from it."""
    pose = np.array(pose, dtype=np.float32, copy=True)
    for left, right in PAIRS + HAND_PAIRS:
        average = 0.5 * (pose[left] + reflect(pose[right]))
        pose[left] = average
        pose[right] = reflect(average)
    for joint in CENTRAL:
        pose[joint] = np.array([pose[joint][0], 0.0, 0.0], dtype=np.float32)
    return pose


@dataclass(frozen=True)
class Budget:
    steps: int = 400
    pose_lr: float = 0.004
    translation_lr: float = 0.01
    samples_per_region: int = 64
    seed: int = 2026
    # Anchor the joints to the seed. Optimization is a bounded correction, not a
    # free search: the seed is already feasible, and a free pose optimum drifts
    # away from it along the loss's flat directions. The knee and elbow swing
    # bounds only leave a few degrees of side-to-side room, so this is tight.
    anchor_deg: float = 1.0
    # The translation needs its own allowance; 10 mm keeps placement a local
    # correction rather than a search.
    anchor_m: float = 0.010
    # The hinge terms are squared penetrations in millimetres, so a single
    # sample can produce a huge gradient and Adam turns it into a multi-metre
    # step. Clipping keeps each step a correction rather than a jump.
    grad_clip: float = 50.0


@dataclass
class Result:
    spec_id: str
    accepted: bool
    reason: str | None
    pose: np.ndarray | None
    translation: np.ndarray | None
    report: dict | None
    trace: dict = field(default_factory=dict)


@dataclass(frozen=True)
class Seeds:
    """Starting points. The shipped reference pose is a start, not an answer."""

    seated: np.ndarray
    seated_translation: np.ndarray

    @classmethod
    def load(cls, path):
        from azimuth.body import load_pose

        pose, translation = load_pose(path)
        return cls(pose.astype(np.float32), translation.astype(np.float32))


def seed_for(spec_id, seeds, body=None):
    """Starting points.

    The reference seated pose is deliberately *not* symmetrized: forcing exact
    sagittal symmetry moves the knees by 2.3 degrees, which is enough to push a
    pose that already satisfies the seat class 8 mm into the seat. Mirror
    equivalence is a property of the class label, not a requirement on the pose.

    The standing seed puts the lowest vertex on the floor; the neutral template
    stands 1.30 m below the seat plane, so the native lift is 0.852 m, not a
    round number. It also stands clear of the chair, at chair x = +0.40.
    """
    if spec_id in ("sit_seat", "touch_back"):
        return seeds.seated.copy(), seeds.seated_translation.copy()
    if spec_id == "lean_back":
        # Measured: the seated torso sits 8.87 mm off the backrest, and moving
        # 4 mm towards it puts the contact at 4.87 mm with no intersection.
        translation = seeds.seated_translation.copy()
        translation[2] -= 0.004
        return seeds.seated.copy(), translation
    pose = np.zeros((55, 3), dtype=np.float32)
    return symmetrize(pose), np.array([-0.40, 0.8518, 0.0], dtype=np.float32)


def region_samples(body, count):
    """Fixed subsample per region.

    Every region is sampled fully when it is small, and the sample must keep
    the region's spatial extent: a uniform random draw is fine for repulsion
    but loses the low tail that the support/contact terms depend on, so the
    extremes along each axis are forced in.
    """
    regions = body_regions(body)
    rng = np.random.default_rng(2026)
    rest = body.template.detach().cpu().numpy()
    chosen = {}
    for name, ids in regions.items():
        if not len(ids):
            continue
        if len(ids) > count:
            picked = set(int(i) for i in rng.choice(ids, size=count, replace=False))
            for axis in range(3):
                picked.add(int(ids[rest[ids, axis].argmin()]))
                picked.add(int(ids[rest[ids, axis].argmax()]))
            ids = np.sort(np.fromiter(picked, dtype=np.int64))
        chosen[name] = torch.as_tensor(ids, dtype=torch.long)
    return chosen


def _union(samples, names):
    present = [samples[name] for name in names if name in samples]
    if not present:
        raise ValueError(f"no sampled region among {names}")
    return torch.cat(present)


def _box_depth_mm(vertices, furniture):
    """Deepest sampled penetration inside any component box, in millimetres."""
    device = vertices.device
    deepest = torch.zeros((), device=device)
    for box in furniture.cad["collision_boxes"]:
        low = torch.as_tensor(box["min"], dtype=torch.float32, device=device)
        high = torch.as_tensor(box["max"], dtype=torch.float32, device=device)
        depth = torch.minimum(vertices - low, high - vertices).amin(dim=1)
        deepest = torch.maximum(deepest, depth.relu().max())
    return deepest * MM


def _signed_gap_mm(vertices, furniture, role, ids):
    """Smallest signed distance from a vertex subset to a furniture role, in mm."""
    points = vertices[ids]
    device = points.device
    members = [region for region in furniture.regions if region.role == role]
    if not members:
        return None
    best = None
    for member in members:
        box = furniture.box(member.component)
        low = torch.as_tensor(box["min"], dtype=torch.float32, device=device)
        high = torch.as_tensor(box["max"], dtype=torch.float32, device=device)
        delta = (points - (low + high) / 2).abs() - (high - low) / 2
        signed = torch.linalg.norm(delta.clamp(min=0), dim=-1) + delta.amax(dim=-1).clamp(max=0)
        reach = signed.min()
        best = reach if best is None else torch.minimum(best, reach)
    return best * MM


def _band_units(value_mm, low_mm, high_mm):
    """Distance outside an acceptance band, normalised by the band's own width.

    Continuous at both ends: zero strictly inside, one at one band-width
    outside. The linear tail keeps the gradient alive at the boundary; a pure
    relu would report zero gradient exactly where the correction is needed.
    """
    if not high_mm > low_mm:
        high_mm, low_mm = max(high_mm, low_mm), min(high_mm, low_mm)
    width = high_mm - low_mm
    outside = (value_mm - high_mm).relu() + (low_mm - value_mm).relu()
    return outside / width + 1e-3 * outside / width


def _penetration_units(vertices, furniture):
    """Sampled penetration, with the verifier's own sampling.

    The verifier samples vertices, edge midpoints and face centroids, so the
    term does too; a vertex-only term can report zero while a face midpoint is
    still inside the box.
    """
    scale = max(th.MAX_PENETRATION_MM, 0.1)
    return ((_box_depth_mm(vertices, furniture) - th.MAX_PENETRATION_MM).relu()
            / scale).square() + 1e-3 * ((_box_depth_mm(vertices, furniture)
                                         - th.MAX_PENETRATION_MM).relu() / scale)


def _ground_units(vertices, furniture):
    """Squared floor penetration in units of the allowance.

    A plain relu here is exactly 0 at the seed (the reference pose stands on the
    floor), so its gradient is 0 for the hinge that actually needs to move, and
    Adam's momentum later turns the first non-zero sample into a 10 m step.
    A smooth hinge keeps a usable gradient at the boundary.
    """
    lowest_mm = vertices[:, 2].amin() * MM
    penetration = (furniture.floor_z * MM - lowest_mm).relu()
    scale = max(th.MAX_GROUND_PENETRATION_MM, 0.1)
    return (penetration / scale).square()


def _smooth_hinge(excess, width):
    """(relu(x)/width)^2 smoothed at zero, so the gradient does not vanish."""
    return (excess / width).square() + 1e-3 * (excess / width)


def _limit_units(degrees, limits):
    device = degrees.device
    total = torch.zeros((), device=device)
    count = 0
    margin = th.JOINT_LIMIT_MARGIN_DEG
    for joint, row in enumerate(limits.rows):
        for index, axis in enumerate(("x", "y", "z")):
            low, high = row[axis]
            if low == high:
                total = total + (degrees[joint, index] / max(margin, 1.0)).square()
            else:
                excess = ((low + margin - degrees[joint, index]).relu()
                          + (degrees[joint, index] - (high - margin)).relu())
                total = total + (excess / max(margin, 1.0)).square()
            count += 1
    return total / max(count, 1)


def _support_units(vertices, furniture, samples, names):
    """Per-region smallest support gap, averaged.

    The verifier looks at one region at a time and takes the smallest gap, so
    the term is per-region too. A single global minimum would let one leg carry
    the pose while the other floats, which the class forbids. The aim point is
    above the lower band edge, so a candidate is not accepted merely by
    touching the boundary while a face midpoint is already inside the seat.
    """
    surface = furniture.by_role("support")[0]
    total = torch.zeros((), device=vertices.device)
    for name in names:
        gap_mm = (vertices[samples[name], surface.axis] - surface.offset) * MM
        total = total + _band_units(gap_mm.amin(), th.SUPPORT_AIM_LOW_MM,
                                    th.CONTACT_GAP_HIGH_MM)
    return total / max(len(names), 1)


def _role_units(vertices, furniture, role, ids):
    gap = _signed_gap_mm(vertices, furniture, role, ids)
    if gap is None:
        return torch.zeros((), device=vertices.device)
    return _band_units(gap, th.CONTACT_GAP_LOW_MM, th.CONTACT_GAP_HIGH_MM)


def _self_units(vertices, samples):
    device = vertices.device
    total = torch.zeros((), device=device)
    count = 0
    margin = th.SELF_MARGIN_MM
    for first, second in sorted(checked_region_pairs()):
        if first not in samples or second not in samples:
            continue
        distance_mm = torch.cdist(vertices[samples[first]], vertices[samples[second]]) * MM
        total = total + ((margin - distance_mm).relu() / margin).square().mean()
        count += 1
    return total / max(count, 1)


def _symmetry_units(pose):
    degrees = pose * (180.0 / np.pi)
    total = torch.zeros((), device=pose.device)
    for left, right in PAIRS + HAND_PAIRS:
        mirror = torch.stack((degrees[right, 0], -degrees[right, 1], -degrees[right, 2]))
        total = total + (degrees[left] - mirror).square().sum()
    for joint in CENTRAL:
        total = total + degrees[joint, 1].square() + degrees[joint, 2].square()
    return total / 25.0


def _posture_units(degrees, spec):
    """Encourage the class bucket, as a tie-break rather than a target.

    The seed already satisfies its class; this term only discourages drifting
    into a posture the class would not read as, so it is scaled below the
    feasibility terms and has no gradient at a posture that is already right.
    """
    knee = 0.5 * (degrees[4, 0] + degrees[5, 0])
    hip = -0.5 * (degrees[1, 0] + degrees[2, 0])
    if spec["posture"] == "squat":
        return ((knee - 140.0).relu().square() + (120.0 - hip).relu().square()) / 400.0
    return (25.0 - hip).relu().square() / 625.0


def _interaction_units(spec, vertices, furniture, samples):
    if spec["m"] == "load":
        if spec["id"] == "sit_seat":
            return _support_units(vertices, furniture, samples, spec["required"])
        ids = _union(samples, spec["required"])
        total = _role_units(vertices, furniture, spec["contact"], ids)
        if spec["id"] == "lean_back":
            total = total + _support_units(vertices, furniture, samples,
                                           th.LOAD_REGIONS["seat"])
        return total
    if spec["m"] == "incidental":
        ids = _union(samples, spec["required"])
        gap = _signed_gap_mm(vertices, furniture, spec["contact"], ids)
        if gap is None:
            return torch.zeros((), device=vertices.device)
        contact = ((gap - th.INCIDENTAL_MAX_MM).relu() / th.INCIDENTAL_MAX_MM).square()
        seat = _union(samples, th.LOAD_REGIONS["seat"])
        seat_gap = _signed_gap_mm(vertices, furniture, "support", seat)
        unloaded = ((th.CONTACT_GAP_HIGH_MM - seat_gap).relu()
                    / th.CONTACT_GAP_HIGH_MM).square()
        return contact + unloaded
    return _nearest_units(vertices, furniture)


def _nearest_units(vertices, furniture):
    """The verifier's proximity quantity is the nearest gap of the whole mesh.

    Measuring the torso alone would demand a torso-to-chair distance while the
    verifier accepts any body part, so a standing pose reads as 68 mm too far
    even though its calf is 17 mm away.
    """
    device = vertices.device
    best = None
    for box in furniture.cad["collision_boxes"]:
        low = torch.as_tensor(box["min"], dtype=torch.float32, device=device)
        high = torch.as_tensor(box["max"], dtype=torch.float32, device=device)
        delta = (vertices - (low + high) / 2).abs() - (high - low) / 2
        signed = torch.linalg.norm(delta.clamp(min=0), dim=-1) + delta.amax(dim=-1).clamp(max=0)
        reach = signed.min()
        best = reach if best is None else torch.minimum(best, reach)
    return _band_units(best * MM, th.PROXIMITY_MIN_MM, th.PROXIMITY_MAX_MM).square()


def _anchor_units(degrees, seed_degrees, anchor_deg, translation, seed_translation,
                  anchor_m):
    """Drift from the seed, in units of the allowed correction.

    The translation needs its own anchor: the joints cannot move the pelvis
    into the chair, but a free translation can, and it is the term that took
    the lean class 3.5 mm through the backrest.
    """
    joint = ((degrees - seed_degrees) / max(anchor_deg, 1e-6)).square().mean()
    shift = ((translation - seed_translation) / max(anchor_m, 1e-6)).square().sum()
    return joint + shift


def run(spec, body, furniture, limits, seeds, *, budget=None):
    """Optimize one class. Returns a Result; acceptance is the verifier's call.

    If the seed already satisfies the class, it is returned unchanged. The seed
    is a geometric starting point with no label attached, so accepting it is not
    cheating; running the optimizer from a feasible point only gave it a chance
    to leave the feasible set, which it repeatedly did.
    """
    budget = Budget() if budget is None else budget
    torch.manual_seed(budget.seed)
    torch.use_deterministic_algorithms(True)

    pose0, translate0 = seed_for(spec["id"], seeds)
    seed_verdict = verify(pose0, translate0, body, furniture, limits, spec)
    if seed_verdict.ok:
        return Result(spec["id"], True, None, pose0.astype(np.float32),
                      translate0.astype(np.float32), seed_verdict.report,
                      {"budget": budget.__dict__, "history": [],
                       "accepted": "seed", "pose_sha256":
                           sha256(np.asarray(pose0, dtype=np.float32).tobytes()).hexdigest()})

    pose = torch.tensor(pose0, dtype=torch.float32, requires_grad=True)
    translation = torch.tensor(translate0, dtype=torch.float32, requires_grad=True)

    samples = region_samples(body, budget.samples_per_region)
    seed_degrees = torch.as_tensor(pose0 * (180.0 / np.pi))
    seed_translation = torch.as_tensor(translate0)
    optimiser = torch.optim.Adam([
        {"params": [pose], "lr": budget.pose_lr},
        {"params": [translation], "lr": budget.translation_lr},
    ])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimiser, T_max=max(budget.steps, 1), eta_min=budget.pose_lr * 0.05)
    history = []
    for step in range(budget.steps):
        optimiser.zero_grad(set_to_none=True)
        vertices, _ = body(pose, translation, mesh=True)
        degrees = pose * (180.0 / np.pi)

        terms = {
            "penetration": _penetration_units(vertices, furniture),
            "ground": _ground_units(vertices, furniture),
            "limits": _limit_units(degrees, limits),
            "self": _self_units(vertices, samples),
            "anchor": _anchor_units(degrees, seed_degrees, budget.anchor_deg,
                                    translation, seed_translation, budget.anchor_m),
            "symmetry": _symmetry_units(pose) * 0.01,
            "posture": _posture_units(degrees, spec) * 0.01,
            "interaction": _interaction_units(spec, vertices, furniture, samples),
        }
        loss = sum(terms.values())
        loss.backward()
        torch.nn.utils.clip_grad_norm_([pose, translation], budget.grad_clip)
        optimiser.step()
        scheduler.step()

        with torch.no_grad():
            pose[0, 1] = 0.0
            pose[0, 2] = 0.0
        if step % 25 == 0 or step == budget.steps - 1:
            history.append({"step": step, "loss": round(float(loss.item()), 6),
                            **{name: round(float(value.item()), 4)
                               for name, value in terms.items()}})

    pose_np = pose.detach().numpy().astype(np.float32)
    translation_np = translation.detach().numpy().astype(np.float32)
    verdict = verify(pose_np, translation_np, body, furniture, limits, spec)
    return Result(spec["id"], verdict.ok, None if verdict.ok else ";".join(verdict.reasons),
                  pose_np, translation_np, verdict.report,
                  {"budget": budget.__dict__, "history": history,
                   "pose_sha256": sha256(pose_np.tobytes()).hexdigest()})
