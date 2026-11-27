"""Template-bound diagnostic for a distal toe seam driven by knee pose correctives.

The original mesh remains authoritative for raw self-intersection, furniture,
floor and support. Only a separately reported self-pair classification is
returned. The counterfactual is evaluated for the original six vertex IDs.
"""

from hashlib import sha256

import igl
import numpy as np
import torch

from azimuth.body import axis_angle_to_matrix

from .fold_diagnostics import _crossing


FROZEN_TEMPLATE_SHA256 = "80c8331d5df423c090e2583c06bbe9229065feb4a1e5c5ea44186a9b75fc9b3e"
_KNEE = 4
_KNEE_FEATURE = slice(9 * (_KNEE - 1), 9 * _KNEE)
# Left distal seam reproduced at 60 and 75 degrees in isolated neutral controls.
_SEAM_PAIRS = frozenset(((4258, 4323), (4258, 15766), (4317, 15766),
                         (4323, 14848), (14789, 15766), (14848, 15766)))
_MAX_NORMAL_EXCURSION_MM = 0.90
_MAX_SEGMENT_MM = 2.50
_MIN_GAP_M = 1e-6
_MAX_DECODE_DIFFERENCE_M = 2e-6


def _template_digest(body):
    digest = sha256()
    for name, dtype in (("template", "<f4"), ("faces", "<i8"), ("weights", "<f4"),
                        ("rest_joints", "<f4"), ("joint_offsets", "<f4"), ("pose_basis", "<f4"),
                        ("model_to_chair", "<f4"), ("parents", "<i8")):
        value = getattr(body, name)
        if isinstance(value, torch.Tensor):
            value = value.detach().cpu().numpy()
        array = np.asarray(value, dtype=dtype, order="C")
        digest.update(name.encode("ascii") + b"\0")
        digest.update(np.asarray(array.shape, dtype="<i8").tobytes())
        digest.update(memoryview(array).cast("B"))
    return digest.hexdigest()


def _triangle_gap(first, second):
    """Minimum finite-triangle distance, with both vertex-face and edge-edge features."""
    hit, _, _, _ = igl.tri_tri_intersection_test_3d(
        *(point.reshape(1, 3) for point in (*first, *second)))
    if hit:
        return 0.
    face = np.array([[0, 1, 2]], dtype=np.int64)
    first_sq = igl.point_mesh_squared_distance(first, second, face)[0]
    second_sq = igl.point_mesh_squared_distance(second, first, face)[0]
    best_sq = min(float(first_sq.min()), float(second_sq.min()))
    for p, p_end in zip(first, np.roll(first, -1, axis=0)):
        u = p_end - p
        a = u @ u
        for q, q_end in zip(second, np.roll(second, -1, axis=0)):
            v = q_end - q
            c = v @ v
            b = u @ v
            det = a * c - b * b
            if det <= 1e-14 * a * c:
                continue
            w = p - q
            d, e = u @ w, v @ w
            s, t = (b * e - c * d) / det, (a * e - b * d) / det
            if 0. <= s <= 1. and 0. <= t <= 1.:
                delta = w + s * u - t * v
                best_sq = min(best_sq, float(delta @ delta))
    return float(np.sqrt(max(0., best_sq)))


class ToeIntrinsicClassifier:
    """Classify the calibrated toe seam on final candidates using a sparse ablation."""

    def __init__(self, body):
        self.body = body
        self.template_sha256 = _template_digest(body)
        self.calibrated = self.template_sha256 == FROZEN_TEMPLATE_SHA256

    @torch.inference_mode()
    def _knee_off(self, q, t, vertex_ids):
        """Return original and counterfactual coordinates with identical LBS transforms."""
        ids = torch.as_tensor(vertex_ids, dtype=torch.long, device=self.body.template.device)
        real, _ = self.body(q, t, vertex_indices=ids)
        local = axis_angle_to_matrix(q)
        rotations = [local[0]]
        for index, parent in enumerate(self.body.parents, 1):
            rotations.append(rotations[parent] @ local[index])
        global_rotations = torch.stack(rotations)
        blend = (self.body.weights[ids] @ global_rotations.flatten(1)).reshape(-1, 3, 3)
        feature = (local[_KNEE] - torch.eye(3, dtype=q.dtype, device=q.device)).flatten()
        basis = self.body.pose_basis.reshape(len(self.body.template), 3, -1)
        delta = basis[ids, :, _KNEE_FEATURE] @ feature
        posed_delta = (blend @ delta.unsqueeze(-1)).squeeze(-1) @ self.body.model_to_chair.T
        return real.cpu().numpy(), (real - posed_delta).cpu().numpy()

    def classify(self, vertices, q, t, pairs):
        """Return intrinsic and blocking partitions without changing mesh or pose."""
        v = np.asarray(vertices, dtype=np.float64)
        if v.shape != tuple(self.body.template.shape) or not np.isfinite(v).all():
            raise ValueError("Expected finite original posed vertices in chair metres.")
        ordered = set()
        for pair in pairs:
            pair = np.asarray(pair)
            if pair.shape != (2,) or pair.dtype.kind not in "iu":
                raise ValueError("Expected a pair of original triangle IDs.")
            a, b = sorted(map(int, pair))
            if not 0 <= a < b < len(self.body.faces):
                raise ValueError("Invalid original triangle IDs.")
            ordered.add((a, b))

        allowed = sorted(ordered & _SEAM_PAIRS) if self.calibrated else []
        rows = {pair: {"pair": list(pair), "reason": "outside_calibrated_toe_seam"
                       if self.calibrated else "unverified_template"} for pair in ordered}
        measured = []
        for pair in allowed:
            ids = self.body.faces[list(pair)]
            first, second = v[ids]
            geom, _ = _crossing(first, second)
            row = rows[pair]
            row.update(original_vertex_ids=ids.tolist(), knee_joint_id=_KNEE,
                       **geom)
            depth = geom.get("max_footprint_negative_extent_mm")
            segment = geom.get("exact_cross_segment_mm")
            if not geom["exact_transverse_crossing"] or depth is None:
                row["reason"] = "unconfirmed_transverse_crossing"
            elif depth > _MAX_NORMAL_EXCURSION_MM or segment > _MAX_SEGMENT_MM:
                row["reason"] = "outside_shallow_bounds"
            else:
                measured.append(pair)

        if measured:
            dtype, device = self.body.template.dtype, self.body.template.device
            q = torch.as_tensor(q, dtype=dtype, device=device)
            t = torch.as_tensor(t, dtype=dtype, device=device)
            if (q.shape != (55, 3) or t.shape != (3,)
                    or not bool(torch.isfinite(q).all() and torch.isfinite(t).all())):
                raise ValueError("Expected finite native SMPL-X pose and translation.")
            vertices_needed = np.unique(self.body.faces[np.asarray(measured).ravel()])
            reproduced, muted = self._knee_off(q, t, vertices_needed)
            for pair in measured:
                ids = self.body.faces[list(pair)]
                indices = np.searchsorted(vertices_needed, ids)
                error = float(np.abs(v[ids] - reproduced[indices]).max())
                row = rows[pair]
                row["max_candidate_decode_difference_mm"] = error * 1000.
                if not error <= _MAX_DECODE_DIFFERENCE_M:
                    row["reason"] = "candidate_pose_mismatch"
                    continue
                off = muted[indices].astype(np.float64)
                gap = _triangle_gap(*off)
                row.update(counterfactual_gap_mm=gap * 1000.,
                           max_corrective_displacement_mm=float(
                               np.linalg.norm(off - reproduced[indices], axis=2).max() * 1000.))
                row["reason"] = ("isolated_knee_corrective" if gap > _MIN_GAP_M
                                 else "counterfactual_contact_or_uncertainty")

        records = []
        output = {"intrinsic_pairs": [], "blocking_pairs": [], "records": records}
        for pair in sorted(ordered):
            row = rows[pair]
            intrinsic = row["reason"] == "isolated_knee_corrective"
            row["classification"] = "intrinsic" if intrinsic else "blocking"
            output["intrinsic_pairs" if intrinsic else "blocking_pairs"].append(row["pair"])
            records.append(row)
        return output
