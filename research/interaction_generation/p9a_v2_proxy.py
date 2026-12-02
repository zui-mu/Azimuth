"""Research-only, shape-aware self-collision energy from current original skin triangles."""

from itertools import combinations_with_replacement

import torch
from torch import nn


ANATOMY = (
    ("pelvis", (0,)), ("torso", (3, 6, 9, 12, 13, 14)),
    ("left_thigh", (1,)), ("right_thigh", (2,)),
    ("left_shin", (4,)), ("right_shin", (5,)),
    ("left_foot", (7, 10)), ("right_foot", (8, 11)),
    ("upper_head", (15,)), ("jaw", (22,)), ("eyes", (23, 24)),
    ("left_upper_arm", (16,)), ("right_upper_arm", (17,)),
    ("left_forearm", (18,)), ("right_forearm", (19,)),
    ("left_hand", (20, *range(25, 40))), ("right_hand", (21, *range(40, 55))),
)
# Geometric broad-phase block size is independent of skin, pose and region.
DEFAULT_PROXY = {"block_faces": 16, "crossing_eps_m": 1.e-7}


def _normal(tri, eps):
    area_normal = torch.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0], dim=-1)
    length = torch.linalg.vector_norm(area_normal, dim=-1)
    return area_normal / length.clamp_min(eps * eps)[:, None], length


def _signed_planes(a, b, eps):
    an, al = _normal(a, eps)
    bn, bl = _normal(b, eps)
    aa, bb = a - a[:, :1], b - a[:, :1]
    ad = ((aa - bb[:, :1]) * bn[:, None]).sum(-1)
    bd = (bb * an[:, None]).sum(-1)
    return aa, bb, an, bn, al, bl, ad, bd


def _interval(triangle, distances, line, eps):
    vertex_projection = (triangle * line[:, None, :]).sum(-1)
    next_distance = distances.roll(-1, dims=1)
    opposite = ((distances < 0) & (next_distance > 0)) | ((distances > 0) & (next_distance < 0))
    denom = torch.where(opposite, distances - next_distance, 1.)
    alpha = torch.where(opposite, distances / denom, 0.)
    edge_projection = torch.lerp(vertex_projection, vertex_projection.roll(-1, dims=1), alpha)
    projections = torch.cat((vertex_projection, edge_projection), dim=1)
    mask = torch.cat((distances.abs() <= eps, opposite), dim=1)
    return (torch.where(mask, projections, torch.inf).amin(1),
            torch.where(mask, projections, -torch.inf).amax(1))


def _crossing_mask(a, b, eps):
    ax, bx, an, bn, al, bl, ad, bd = _signed_planes(a, b, eps)
    common = torch.cross(an, bn, dim=1)
    sine = torch.linalg.vector_norm(common, dim=1)
    common = common / sine.clamp_min(1.e-7)[:, None]
    a0, a1 = _interval(ax, ad, common, eps)
    b0, b1 = _interval(bx, bd, common, eps)
    overlap = torch.minimum(a1, b1) - torch.maximum(a0, b0)
    a_positive = (ad.amax(1) > eps) & (ad.amin(1) < -eps)
    b_positive = (bd.amax(1) > eps) & (bd.amin(1) < -eps)
    return ((al > eps * eps) & (bl > eps * eps) & (sine > 1.e-7)
            & (overlap > eps) & a_positive & b_positive)


def _penetration(a, b, eps):
    _, _, _, _, _, _, ad, bd = _signed_planes(a, b, eps)
    # For confirmed crossings, the deepest vertex along either outward face normal
    # gives the residual and push direction. This is an extrapolated local depth.
    return torch.maximum(-ad.amin(1), -bd.amin(1)).clamp_min(0.)


def pair_severity(a, b, eps):
    """Metre-valued surrogate for transverse finite-triangle crossings."""
    with torch.no_grad():
        hits = _crossing_mask(a, b, eps)
    return torch.where(hits, _penetration(a, b, eps), 0.)


def regional_loss(values, regions, tolerances):
    peaks = tolerances.new_zeros(len(tolerances)).scatter_reduce(
        0, regions, values, reduce="amax", include_self=True)
    excess = (peaks - tolerances).clamp_min(0.)
    return excess.square().sum(), peaks


def _blocks(template, faces, size):
    """Static balanced groups whose AABBs are recomputed from every posed mesh."""
    centers = template[faces].mean(1)
    blocks = []

    def split(ids):
        if len(ids) <= size:
            blocks.append(nn.functional.pad(ids, (0, size - len(ids)), value=-1))
            return
        coords = centers[ids]
        axis = (coords.amax(0) - coords.amin(0)).argmax()
        ordered = ids[coords[:, axis].argsort(stable=True)]
        cut = len(ordered) // 2
        split(ordered[:cut])
        split(ordered[cut:])

    split(torch.arange(len(faces)))
    return torch.stack(blocks)


def _face_regions(weights, faces):
    joint_region = torch.empty(weights.shape[-1], dtype=torch.long)
    for region, (_, ids) in enumerate(ANATOMY):
        joint_region[list(ids)] = region
    return joint_region[weights[faces].sum(1).argmax(1)]


def _components(faces):
    """Give each shared-edge shell a stable index without a mesh dependency."""
    parent = list(range(len(faces)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    owner = {}
    for i, (a, b, c) in enumerate(faces.tolist()):
        for u, v in ((a, b), (b, c), (c, a)):
            edge = (min(u, v), max(u, v))
            i_root, other = find(i), find(owner.setdefault(edge, i))
            parent[max(i_root, other)] = min(i_root, other)
    roots = [find(i) for i in range(len(faces))]
    compact = {k: i for i, k in enumerate(sorted(set(roots)))}
    return torch.tensor([compact[k] for k in roots], dtype=torch.long), len(compact)


def _pair_keys(a, b, width):
    return torch.minimum(a, b) * width + torch.maximum(a, b)


def _contains(sorted_keys, keys):
    if not sorted_keys.numel():
        return torch.zeros_like(keys, dtype=torch.bool)
    slots = torch.searchsorted(sorted_keys, keys).clamp_max(len(sorted_keys) - 1)
    return sorted_keys[slots] == keys


class _SelfProxy(nn.Module):
    def __init__(self, model, config, calibration, scale):
        super().__init__()
        self.eps = float(config["crossing_eps_m"])
        self.scale = scale
        device = model.template.device
        cpu_faces = torch.as_tensor(model.faces, dtype=torch.long, device="cpu")
        cpu_weights = model.weights.detach().cpu()
        blocks = _blocks(model.template.detach().cpu(), cpu_faces, int(config["block_faces"]))
        self.register_buffer("faces", cpu_faces.to(device))
        self.register_buffer("blocks", blocks.to(device))
        self.register_buffer("block_valid", (blocks >= 0).to(device))
        self.register_buffer("labels", _face_regions(cpu_weights, cpu_faces).to(device))
        components, self.component_count = _components(cpu_faces)
        self.register_buffer("components", components.to(device))
        pairs = tuple(combinations_with_replacement(range(len(ANATOMY)), 2))
        self.regions = tuple(f"{ANATOMY[a][0]}×{ANATOMY[b][0]}" for a, b in pairs)
        slots = torch.empty((len(ANATOMY), len(ANATOMY)), dtype=torch.long)
        for slot, (a, b) in enumerate(pairs):
            slots[a,b] = slots[b,a] = slot
        self.register_buffer("regions_by_labels", slots.to(device))
        tol = {} if calibration is None else calibration
        if set(tol) - set(self.regions):
            raise ValueError("Unrecognized self-collision calibration region.")
        margins = model.template.new_tensor([tol.get(name, 0.) for name in self.regions])
        if not bool(torch.isfinite(margins).all()) or bool((margins < 0).any()):
            raise ValueError("Region tolerances must be finite and nonnegative metres.")
        self.register_buffer("tolerances_m", margins)

        # The same-shape rest model contains intrinsic crossings. Only the
        # native eye-shell interfaces are extended beyond exact rest witnesses.
        with torch.no_grad():
            rest = model.template
            a, b = self._witnesses(rest[self.faces])
            rest_keys = (a * len(self.faces) + b).unique(sorted=True)
            by_name = {name: i for i, (name, _) in enumerate(ANATOMY)}
            self.eye_pair = int(slots[by_name["upper_head"], by_name["eyes"]])
            eye = self._eye_interface(a, b)
            component_keys = _pair_keys(self.components[a[eye]], self.components[b[eye]],
                                        self.component_count).unique(sorted=True)
        self.register_buffer("rest_keys", rest_keys)
        self.register_buffer("native_eye_shell_keys", component_keys)

    def _eye_interface(self, a, b):
        return ((self.regions_by_labels[self.labels[a], self.labels[b]] == self.eye_pair) &
                (self.components[a] != self.components[b]))

    @torch.no_grad()
    def _witnesses(self, triangles):
        lo, hi = triangles.amin(1), triangles.amax(1)
        indices = self.blocks.clamp_min(0)
        block_lo = torch.where(self.block_valid[..., None], lo[indices], torch.inf).amin(1)
        block_hi = torch.where(self.block_valid[..., None], hi[indices], -torch.inf).amax(1)
        block_overlap = ((block_lo[:, None, 0] <= block_hi[None, :, 0]) &
                         (block_hi[:, None, 0] >= block_lo[None, :, 0]))
        for axis in (1, 2):
            block_overlap &= block_lo[:, None, axis] <= block_hi[None, :, axis]
            block_overlap &= block_hi[:, None, axis] >= block_lo[None, :, axis]
        bi, bj = block_overlap.triu().nonzero(as_tuple=True)
        left, right = self.blocks[bi, :, None], self.blocks[bj, None, :]
        safe_left, safe_right = left.clamp_min(0), right.clamp_min(0)
        keep = ((left >= 0) & (right >= 0) &
                ((bi != bj)[:, None, None] | (left < right)))
        for axis in (0, 1, 2):
            keep &= lo[safe_left, axis] <= hi[safe_right, axis]
            keep &= hi[safe_left, axis] >= lo[safe_right, axis]
        slot, pi, pj = keep.nonzero(as_tuple=True)
        a, b = left[slot, pi, 0], right[slot, 0, pj]
        a, b = torch.minimum(a, b), torch.maximum(a, b)
        disjoint = (self.faces[a, :, None] != self.faces[b, None, :]).all(dim=(1, 2))
        a, b = a[disjoint], b[disjoint]
        hits = _crossing_mask(triangles[a], triangles[b], self.eps)
        return a[hits], b[hits]

    def forward(self, vertices, joints):
        """Return a scalar energy and tensors in the fixed region order."""
        triangles = vertices[self.faces]
        a, b = self._witnesses(triangles.detach())
        native = _contains(self.rest_keys, a * len(self.faces) + b)
        shell_keys = _pair_keys(self.components[a], self.components[b], self.component_count)
        native |= self._eye_interface(a, b) & _contains(self.native_eye_shell_keys, shell_keys)
        a, b = a[~native], b[~native]
        regions = self.regions_by_labels[self.labels[a], self.labels[b]]
        depths = _penetration(triangles[a], triangles[b], self.eps)
        loss, peaks = regional_loss(depths, regions, self.tolerances_m)
        counts = torch.zeros_like(self.tolerances_m, dtype=torch.long).scatter_add(
            0, regions, torch.ones_like(regions))
        return loss / self.scale**2, dict(
            peak_m=peaks.detach(), excess_m=(peaks-self.tolerances_m).clamp_min(0.).detach(),
            counts=counts.detach(), loss_m2=loss.detach())


def make_proxy(model, protocol, runtime_calibration=None):
    """Create the geometry-only proxy returning normalized loss and metre telemetry."""
    gpu = protocol.get("gpu", protocol)
    v2 = gpu.get("v2", gpu)
    config = {**DEFAULT_PROXY, **v2.get("proxy", {})}
    if runtime_calibration is None:
        runtime_calibration = config.get("calibration_m", {})
    scale = float(gpu.get("geometry", {}).get("distance_scale_m", .010))
    if (int(config["block_faces"]) < 2 or not 0. < float(config["crossing_eps_m"]) < 1.
            or not 0. < scale < 1.):
        raise ValueError("Invalid self-collision proxy constants.")
    return _SelfProxy(model, config, runtime_calibration, scale)


