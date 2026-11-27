"""Independent static acceptance of a posed SMPL-X and a contact graph."""
from dataclasses import dataclass, field
from time import perf_counter

import numpy as np
import igl
from scipy.optimize import linprog
from scipy.spatial.transform import Rotation
import torch

from .geometry import SURFACE_EPS_M, OriginalMesh, check_meshes, self_crossings

CONTACT_GAP_M = .010
GROUND_HEIGHT_M = 0.
FRICTION = .5
SMPLX_MOUTH_BOUNDARY_EDGES = 32


def _combine_status(statuses):
    if "fail" in statuses:
        return "fail"
    return "uncertain" if "uncertain" in statuses else "pass"


def contact_measurement(vertices, cad, contact):
    """Evaluate positive contact or negative clearance on a finite, named surface."""
    ids = np.asarray(contact["samples"])
    role = contact["role"]
    surface = contact["surface"]
    if (role not in {"touch", "support", "clearance"} or ids.ndim != 1 or not len(ids) or
            not np.issubdtype(ids.dtype, np.integer) or ids.min() < 0 or ids.max() >= len(vertices)
            or len(np.unique(ids)) != len(ids)):
        raise ValueError(f"Invalid contact constraints for {contact['body_part']!r}.")
    points = vertices[ids]
    if surface == "ground":
        closest = points.copy()
        closest[:, 2] = GROUND_HEIGHT_M
        normal = np.broadcast_to([0., 0., 1.], points.shape)
        clearance = points[:, 2] - GROUND_HEIGHT_M
        distance = np.abs(clearance)
    else:
        hit = cad.nearest(points, surface)
        closest, normal, distance = hit.closest_m, hit.normal, hit.distance_m
        clearance = np.einsum("ij,ij->i", points - closest, normal)
    max_gap = float(contact.get("max_gap_m", CONTACT_GAP_M))
    min_gap = float(contact.get("min_gap_m", CONTACT_GAP_M))
    if not np.isfinite([max_gap, min_gap]).all() or min(max_gap, min_gap) <= 0:
        raise ValueError("Contact and clearance windows must be finite and positive.")
    close = (distance <= max_gap) & (clearance >= -SURFACE_EPS_M)
    count = int(close.sum())
    if role == "clearance":
        clearance_to_region = clearance if surface == "ground" else distance
        ok = bool(np.all(clearance_to_region >= min_gap))
    else:
        required = 1 if role == "touch" else max(min(3, len(ids)), int(np.ceil(.15 * len(ids))))
        ok = count >= required
    return dict(status="pass" if ok else "fail", body_part=contact["body_part"], surface=surface,
                role=role, sample_count=len(ids), close_count=count,
                min_distance_mm=float(distance.min() * 1000),
                p50_distance_mm=float(np.median(distance) * 1000),
                min_signed_normal_mm=float(clearance.min() * 1000),
                points_m=closest[close].tolist(), normals=normal[close].tolist())


def joint_prior(q):
    """A small local joint sanity screen. Rotation angles here have no training component."""
    if np.shape(q) != (55, 3) or not np.isfinite(q).all():
        raise ValueError("Expected finite 55×3 native rotations in radians.")
    lower = Rotation.from_rotvec(np.asarray(q)[[4, 5, 12, 15]].astype(float)).as_matrix()
    knee_flexion = np.rad2deg(np.arctan2(lower[:2, 2, 1], lower[:2, 1, 1]))
    neck_head = lower[2] @ lower[3]
    head_yaw = float(np.rad2deg(np.arctan2(neck_head[0, 2], neck_head[2, 2])))
    wrists = Rotation.from_rotvec(np.asarray(q)[[20, 21]].astype(float)).as_quat()
    # The neutral SMPL-X forearm axis is close to native X for both sides.
    wrist_roll = np.rad2deg(2 * np.arctan2(np.abs(wrists[:, 0]), np.abs(wrists[:, 3])))
    rules = {"left_knee_bend": -8 <= knee_flexion[0] <= 155,
             "right_knee_bend": -8 <= knee_flexion[1] <= 155,
             "head_axial_rotation": abs(head_yaw) <= 85,
             "left_wrist_axial_rotation": wrist_roll[0] <= 90,
             "right_wrist_axial_rotation": wrist_roll[1] <= 90}
    violations = [name for name, ok in rules.items() if not ok]
    return dict(status="fail" if violations else "pass", violations=violations,
                knee_flexion_deg=knee_flexion.tolist(), head_yaw_deg=head_yaw,
                wrist_axial_deg=wrist_roll.tolist())


def estimated_com(joints):
    """Symmetric segmented centre-of-mass proxy using furniture-frame joints."""
    segments = [
        (0, 9, .32, .43), (9, 12, .13, .5), (12, 15, .078, .74),
        (1, 4, .10, .43), (2, 5, .10, .43), (4, 7, .0465, .43), (5, 8, .0465, .43),
        (7, 10, .0145, .5), (8, 11, .0145, .5),
        (16, 18, .028, .44), (17, 19, .028, .44),
        (18, 20, .016, .43), (19, 21, .016, .43),
        (20, 20, .006, 0.), (21, 21, .006, 0.),
    ]
    total = sum(mass for _, _, mass, _ in segments)
    return sum(mass * ((1-alpha) * joints[a] + alpha * joints[b])
               for a, b, mass, alpha in segments) / total


def support_equilibrium(com, points, normals, *, friction=FRICTION, groups=None, minimum_loads=None):
    """Fixed-furniture force and moment feasibility with a conservative linear friction cone."""
    points = np.asarray(points, dtype=float).reshape(-1, 3)
    normals = np.asarray(normals, dtype=float).reshape(-1, 3)
    if (len(points) != len(normals) or not np.isfinite([points, normals]).all() or
            not np.allclose(np.linalg.norm(normals, axis=1), 1.) or
            not np.isfinite(friction) or friction < 0):
        raise ValueError("Support requires paired finite contact points and normals.")
    if not len(points):
        return dict(status="uncertain", reason="no_support_samples", max_wrench_residual=None,
                    friction=friction, point_count=0)
    matrix = []
    for point, normal in zip(points, normals, strict=True):
        axis = np.eye(3)[np.argmin(np.abs(normal))]
        tangent = np.cross(axis, normal)
        tangent /= np.linalg.norm(tangent)
        bitangent = np.cross(normal, tangent)
        for direction in (tangent, -tangent, bitangent, -bitangent):
            force = normal + friction * direction
            matrix.append(np.r_[force, np.cross(point - com, force)])
    matrix = np.array(matrix).T
    gravity = np.array([0., 0., 1., 0., 0., 0.])
    group_rows = None
    group_names = []
    if groups is not None:
        if len(groups) != len(points):
            raise ValueError("Support group list must align with the points.")
        group_names = list(dict.fromkeys(groups))
        point_groups = np.asarray(groups)
        group_rows = np.repeat(np.asarray([point_groups == group for group in group_names]), 4, axis=1)
    group_floor = .01
    requested = minimum_loads or {}
    if set(requested) - set(group_names) or any(not np.isfinite(v) or not 0 <= v <= 1
                                                for v in requested.values()):
        raise ValueError("Minimum loads must refer to declared support groups and be fractions of weight.")
    minima = [max(group_floor,requested.get(group,group_floor)) for group in group_names]
    fit = linprog(np.ones(matrix.shape[1]), A_eq=matrix, b_eq=gravity,
                  A_ub=-group_rows.astype(float) if group_rows is not None else None,
                  b_ub=-np.asarray(minima) if group_names else None,
                  bounds=(0, None), method="highs")
    status = "pass" if fit.success else "fail" if fit.status == 2 else "uncertain"
    residual = float(np.max(np.abs(matrix @ fit.x - gravity))) if fit.success else None
    loads = dict(zip(group_names, (group_rows @ fit.x).tolist(), strict=True)) if (
        fit.success and group_rows is not None) else {}
    return dict(status=status, reason=fit.message, max_wrench_residual=residual,
                friction=friction, point_count=len(points),
                minimum_normal_load_fraction=group_floor if group_names else None,
                requested_normal_load_fractions=dict(zip(group_names,minima,strict=True)) if requested else {},
                normal_load_fractions=loads)


@dataclass
class StaticVerifier:
    """Own an independent body decode and immutable, same-shape resting references."""
    body: object
    allow_joint_folds: bool = False
    allow_intrinsic_toes: bool = False
    allow_thigh_contacts: bool = False
    thigh_atlas: object = field(init=False, default=None, repr=False)

    def __post_init__(self):
        with torch.inference_mode():
            mesh, _ = self.body(torch.zeros(55, 3), torch.zeros(3))
        faces = self.body.faces
        self.baseline_pairs = frozenset(map(tuple, self_crossings(mesh.numpy(), faces)["pairs"]))
        weights = self.body.weights.numpy()
        face_labels = weights[faces].sum(axis=1).argmax(axis=1)
        self.face_labels = face_labels
        _, self.face_components = igl.facet_components(faces)
        self.intrinsic_patch_pairs = set()
        self.eyeball_interfaces = set()
        self.fold_classifier = None
        self.toe_classifier = None
        if self.allow_thigh_contacts:
            from .thigh_contact import ThighAtlas
            self.thigh_atlas = ThighAtlas(self.body)
        if (len(weights), len(faces)) != (10475, 20908):
            return
        # The official mesh already crosses in eyeglobes, inner mouth and the touching toe skin.
        # The intersection curve can migrate to the adjoining face after posing.
        # Restrict this reference to one ring of each exact resting hit and the same pair of skin labels.
        incident = [[] for _ in weights]
        for i, face in enumerate(faces):
            for vertex in face:
                incident[vertex].append(i)
        neighborhoods = {}
        known = {(10,10),(11,11),(15,22),(15,23),(15,24)}
        for a, b in self.baseline_pairs:
            label_pair = tuple(sorted((face_labels[a], face_labels[b])))
            if label_pair not in known:
                continue
            if label_pair in {(15,23),(15,24)} and self.face_components[a] != self.face_components[b]:
                self.eyeball_interfaces.add((label_pair, tuple(sorted(self.face_components[[a,b]]))))
            for i in (a,b):
                if i not in neighborhoods:
                    neighborhoods[i] = {j for vertex in faces[i] for j in incident[vertex]
                                        if face_labels[i] == face_labels[j]}
            self.intrinsic_patch_pairs.update(
                (min(i,j),max(i,j)) for i in neighborhoods[a] for j in neighborhoods[b] if i != j)
        if self.allow_joint_folds:
            from .fold_diagnostics import FoldClassifier
            self.fold_classifier = FoldClassifier(self.body)
        if self.allow_intrinsic_toes:
            from .toe_intrinsic import ToeIntrinsicClassifier
            self.toe_classifier = ToeIntrinsicClassifier(self.body)

    def _self_intersection(self, vertices, q, t, *, exhaustive, thigh_rows=()):
        crossed = self_crossings(vertices, self.body.faces, bulk=not exhaustive)
        original = set(map(tuple, crossed["pairs"]))
        migrated = (original - self.baseline_pairs) & self.intrinsic_patch_pairs
        unclassified = original - self.baseline_pairs - migrated
        # Eyeballs are separate components within the SMPL-X head shell.
        # Count their interface with head skin separately from body interpenetration.
        eye_interface = {(a,b) for a,b in unclassified
                         if (tuple(sorted(self.face_labels[[a,b]])),
                             tuple(sorted(self.face_components[[a,b]]))) in self.eyeball_interfaces}
        newly_seen = unclassified - eye_interface
        fold_audit = (self.fold_classifier.classify(vertices, sorted(newly_seen), exhaustive=exhaustive)
                      if self.fold_classifier is not None else
                      dict(fold_pairs=[],blocking_pairs=sorted(map(list,newly_seen)),records=[]))
        toe_audit = (self.toe_classifier.classify(vertices,q,t,fold_audit["blocking_pairs"])
                     if self.toe_classifier is not None else
                     dict(intrinsic_pairs=[],blocking_pairs=fold_audit["blocking_pairs"],records=[]))
        thigh_audit = (self.thigh_atlas.classify(vertices, toe_audit["blocking_pairs"], thigh_rows)
                       if self.thigh_atlas is not None and thigh_rows else
                       dict(touch_pairs=[], blocking_pairs=toe_audit["blocking_pairs"], records=[]))
        new = {tuple(pair) for pair in thigh_audit["blocking_pairs"]}
        folds = {tuple(pair) for pair in fold_audit["fold_pairs"]}
        toes = {tuple(pair) for pair in toe_audit["intrinsic_pairs"]}
        thigh = {tuple(pair) for pair in thigh_audit["touch_pairs"]}
        groups = (new, folds, toes, thigh)
        if set.union(*groups) != newly_seen or sum(map(len, groups)) != len(newly_seen):
            raise RuntimeError("Self-contact classification must keep a disjoint exact pair ledger.")
        retained = original & self.baseline_pairs
        result = dict(status="fail" if new else "pass",
            raw_status=crossed["status"], raw_pairs=crossed["count"], resting_pairs=len(self.baseline_pairs),
            retained_resting_pairs=len(retained), migrated_intrinsic_pair_count=len(migrated),
            eyeball_shell_pair_count=len(eye_interface),
            new_before_joint_fold_pairs=len(newly_seen),
            adjacent_joint_fold_count=len(folds),adjacent_joint_fold_pairs=sorted(map(list,folds)),
            intrinsic_toe_pair_count=len(toes),intrinsic_toe_pairs=sorted(map(list,toes)),
            toe_calibration_hash=self.toe_classifier.template_sha256 if self.toe_classifier is not None else None,
            intrinsic_toe_audit=[r for r in toe_audit["records"] if "original_vertex_ids" in r],
            blocking_before_toe_exception=len(new)+len(toes)+len(thigh),
            cross_label_blocking_count=int(sum(self.face_labels[a]!=self.face_labels[b] for a,b in new)),
            same_label_blocking_count=int(sum(self.face_labels[a]==self.face_labels[b] for a,b in new)),
            joint_fold_policy="diagnosed_local" if self.fold_classifier is not None else "strict_baseline",
            joint_fold_audit=fold_audit["records"],
            new_pair_count=len(new), new_pairs=sorted(map(list, new)),
            new_label_pairs=[list(map(int, sorted(self.face_labels[list(pair)]))) for pair in sorted(new)],
            resting_pairs_present=sorted(map(list, retained)), migrated_intrinsic_pairs=sorted(map(list, migrated)),
            eyeball_shell_pairs=sorted(map(list, eye_interface)))
        if self.thigh_atlas is not None:
            result.update(thigh_touch_pair_count=len(thigh),
                          thigh_touch_pairs=sorted(map(list, thigh)),
                          thigh_touch_audit=thigh_audit["records"],
                          blocking_before_thigh_touch=len(new)+len(thigh))
        return result

    def evaluate(self, q, t, cad: OriginalMesh, contacts, *, repair_witnesses=None):
        """Evaluate a pose, preserving optional retry witnesses on hard failures.

        None performs a complete audit. Boolean values select search screening
        and indicate whether any recovery budget remains.
        """
        timings = {}
        start = perf_counter()
        quality = joint_prior(q)
        with torch.inference_mode():
            mesh, joints = self.body(torch.tensor(q, dtype=torch.float32), torch.tensor(t, dtype=torch.float32))
        vertices, joints = mesh.numpy(), joints.numpy()
        min_ground = float(vertices[:, 2].min() - GROUND_HEIGHT_M)
        ground_status = "fail" if min_ground < -SURFACE_EPS_M else "pass"
        timings["decode_s"] = perf_counter() - start

        start = perf_counter()
        foreign = check_meshes(vertices, self.body.faces, cad, body_opening_edges=SMPLX_MOUTH_BOUNDARY_EDGES)
        timings["cad_s"] = perf_counter() - start

        start = perf_counter()
        thigh_rows = []
        rows = []
        for edge in contacts:
            if self.thigh_atlas is not None and edge["surface"] in ("left_thigh", "right_thigh"):
                row = self.thigh_atlas.measure_contact(vertices, edge)
                thigh_rows.append(row)
            else:
                row = contact_measurement(vertices, cad, edge)
            rows.append(row)
        contact_status = _combine_status([r["status"] for r in rows]) if rows else "uncertain"
        com = estimated_com(joints)
        supports = [r for r in rows if r["role"] == "support" and r["status"] == "pass"]
        points = [p for r in supports for p in r["points_m"]]
        normals = [n for r in supports for n in r["normals"]]
        groups = [f"{i}:{row['body_part']}" for i, row in enumerate(supports) for _ in row["points_m"]]
        support = support_equilibrium(com, points, normals, groups=groups)
        missing = [row["body_part"] for row in rows
                   if row["role"] == "support" and row["status"] != "pass"]
        if missing:
            support["status"] = "fail"
            support["reason"] = "declared_support_contact_missing"
        support["missing_support_groups"] = missing
        support["estimated_com_m"] = com.tolist()
        timings["contact_support_s"] = perf_counter() - start

        self_start = perf_counter()
        hard_statuses = [foreign["status"], ground_status, contact_status, support["status"], quality["status"]]
        can_use_witnesses = bool(repair_witnesses and contact_status=="pass" and quality["status"]=="pass")
        if repair_witnesses is not None and "fail" in hard_statuses and not can_use_witnesses:
            self_intersection = dict(status="not_checked", new_pair_count=None, adjacent_joint_fold_count=None,
                                     cross_label_blocking_count=None, same_label_blocking_count=None,
                                     intrinsic_toe_pair_count=None, new_pairs=[], adjacent_joint_fold_pairs=[])
            timings["self_cross_s"] = 0.
        else:
            self_intersection = self._self_intersection(vertices, q, t,
                                                       exhaustive=repair_witnesses is None,
                                                       thigh_rows=thigh_rows)
            timings["self_cross_s"] = perf_counter() - self_start
            if thigh_rows:
                proven = {}
                for pair in self_intersection["thigh_touch_audit"]:
                    if pair["classification"] == "thigh_touch":
                        key = (pair["body_part"], pair["surface"])
                        proven[key] = proven.get(key, 0) + 1
                for row in thigh_rows:
                    count = proven.get((row["body_part"], row["surface"]), 0)
                    row["crossing_witness_count"] = count
                    if row["requires_crossing_witness"]:
                        row["status"] = "pass" if count else "fail"
                contact_status = _combine_status([r["status"] for r in rows])
        self_status = self_intersection["status"]
        geometry = _combine_status([foreign["status"], ground_status,
                                    "uncertain" if self_status=="not_checked" else self_status])
        checks = dict(geometry=geometry, contacts=contact_status, support=support["status"],
                      naturalness=quality["status"])
        return dict(status=_combine_status(list(checks.values())), checks=checks, cad=foreign,
                    self_intersection=self_intersection, ground_min_mm=min_ground * 1000,
                    contacts=rows, support=support, naturalness=quality, timing_s=timings)
