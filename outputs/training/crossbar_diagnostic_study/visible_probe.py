"""Build one matched visual-cue intervention from calibrated SMPL-X references."""

from dataclasses import dataclass
from pathlib import Path
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
PARENT = HERE.with_name("crossbar_response_study")
sys.path.insert(0, str(PARENT))

from bar_data import LOCAL, engine, training_data
from direct_model import digest, read, write
from evidence_data import CAMERAS, FEATURES, JOINTS, LIFT
from azimuth.collision import _body_regions
from azimuth.training.geometry_labels import _box_occlusion
from azimuth.training.geometry_pose_net import project_joints, triangulate_joints

WIDTH = 40
LABELS = (
    "left_knee", "right_knee", "left_ankle", "right_ankle", "left_foot", "right_foot",
    "left_heel", "left_forefoot", "right_heel", "right_forefoot",
)
MODES = ("predicted", "reference", "predicted_native", "reference_visible")
CONFIDENCE_MIN = .20

# Joint centers sit below their own skin. An accepted target surface must be
# nearby and influenced by that side's adjacent bones, not the foreground leg.
JOINT_SUPPORT = (
    (1, 4), (2, 5), (4, 7, 10), (5, 8, 11), (7, 10), (8, 11),
    (7, 10), (7, 10), (8, 11), (8, 11),
)
MAX_TARGET_DEPTH_M = (.12, .12, .10, .10, .13, .13, .10, .10, .10, .10)


@dataclass(frozen=True)
class VisualEvidence:
    cameras: torch.Tensor
    predicted_xy: torch.Tensor
    predicted_confidence: torch.Tensor
    reference_xy: torch.Tensor
    visible: torch.Tensor
    framed: torch.Tensor
    reference_xyz: torch.Tensor


def line_of_sight(origins, points, triangles, supporting_faces, max_depth_m, boxes):
    """Return V×J visibility from posed triangles and registered furniture boxes.

    Only the first human hit is consulted. A hit on the target part near the
    landmark represents its visible skin, so furniture behind that skin does
    not invalidate the observation.
    """
    origins, points = np.asarray(origins), np.asarray(points)
    supporting_faces, max_depth_m = np.asarray(supporting_faces), np.asarray(max_depth_m)
    direction = points[None] - origins[:, None]
    segment_end = np.ones(direction.shape[:-1])
    exposed = np.ones(direction.shape[:-1], dtype=bool)
    vertex = triangles[:, 0]
    edge1 = triangles[:, 1] - vertex
    edge2 = triangles[:, 2] - vertex
    epsilon = 1e-6

    for view, origin in enumerate(origins):
        offset = origin - vertex
        cross_offset = np.cross(offset, edge1)
        for joint, ray in enumerate(direction[view]):
            normal = np.cross(ray, edge2)
            determinant = np.einsum("ij,ij->i", edge1, normal)
            valid = np.abs(determinant) > 1e-12
            inverse = np.divide(1., determinant, out=np.zeros_like(determinant), where=valid)
            u = inverse * np.einsum("ij,ij->i", offset, normal)
            v = inverse * (cross_offset @ ray)
            fraction = inverse * np.einsum("ij,ij->i", edge2, cross_offset)
            valid &= (u >= -epsilon) & (v >= -epsilon) & (u + v <= 1. + epsilon)
            valid &= (fraction > epsilon) & (fraction <= 1. + epsilon)
            if not valid.any():
                continue
            first = int(np.argmin(np.where(valid, fraction, np.inf)))
            gap = (1. - fraction[first]) * np.linalg.norm(ray)
            exposed[view, joint] = supporting_faces[joint, first] and gap <= max_depth_m[joint]
            segment_end[view, joint] = min(1., fraction[first])

    occluded = _box_occlusion(
        torch.as_tensor(origins[:, None]),
        torch.as_tensor(direction * segment_end[..., None]),
        boxes,
    )
    return exposed & ~occluded.numpy()


def build_visibility(data, indices, camera_indices, *, template, faces, weights, reference_root=None):
    """Match ground-truth projections to the exact cached lower-locator cameras."""
    root = Path(reference_root) if reference_root is not None else LOCAL
    indices = torch.as_tensor(indices, dtype=torch.long)
    camera_indices = torch.as_tensor(camera_indices, dtype=torch.long)
    selected = data.tokens[indices[:, None], camera_indices]
    cameras = selected[..., CAMERAS]
    pred_xy = selected[..., FEATURES:FEATURES + 20].unflatten(-1, (10, 2))
    pred_conf = selected[..., FEATURES + 20:FEATURES + 30]

    pads = [_body_regions(template)[side][part]
            for side in ("left", "right") for part in ("heel", "forefoot")]
    faces = np.asarray(faces)
    weights = np.asarray(weights)
    supporting_faces = np.stack([
        weights[:, list(joints)].sum(axis=1)[faces].mean(axis=1) >= .5 for joints in JOINT_SUPPORT
    ])
    masks, targets = [], []
    for sample, index in enumerate(indices.tolist()):
        row = data.items[index]["row"]
        mesh_file = root / "references" / "cases" / row["id"] / "reference" / "mesh.npz"
        if digest(mesh_file) != row["reference_sha256"]["mesh.npz"]:
            raise RuntimeError(f"Reference mesh receipt mismatch for {row['id']}")
        with np.load(mesh_file, allow_pickle=False) as saved:
            mesh = saved["vertices"]
        stations = [mesh[ids][np.argsort(mesh[ids, 2])[:6]].mean(0) for ids in pads]
        xyz = torch.cat((data.joints[index, list(JOINTS)], pred_xy.new_tensor(np.asarray(stations))))
        targets.append(xyz)
        asset = data.assets[row["furniture"]]
        boxes = [(box["min"], box["max"]) for box in asset["collision_boxes"]]
        rig = cameras[sample]
        rotation = rig[..., :9].unflatten(-1, (3, 3))
        origins = -(rotation.transpose(-1, -2) @ rig[..., 9:12, None]).squeeze(-1)
        clear = line_of_sight(origins.numpy(), xyz.numpy(), mesh[faces],
                              supporting_faces, MAX_TARGET_DEPTH_M, boxes)
        masks.append(torch.from_numpy(clear))
    xyz = torch.stack(targets)
    xy, depth = project_joints(xyz, cameras)
    framed = (depth > .05) & ((xy >= 0.) & (xy <= 1.)).all(-1)
    return VisualEvidence(cameras, pred_xy, pred_conf, xy, framed & torch.stack(masks), framed, xyz)


def observation_inputs(evidence, mode):
    if mode not in MODES:
        raise ValueError(f"Unknown visual cue mode {mode}")
    confidence = evidence.predicted_confidence.clamp(0., 1.)
    predicted_available = confidence >= CONFIDENCE_MIN
    if mode == "predicted_native":
        return evidence.predicted_xy, confidence.masked_fill(~predicted_available, 0.)
    if mode == "reference_visible":
        return evidence.reference_xy, evidence.visible.to(confidence)
    valid = (evidence.visible & predicted_available).to(confidence)
    coordinates = evidence.predicted_xy if mode == "predicted" else evidence.reference_xy
    return coordinates, valid


def triangulated_observations(evidence, mode):
    points, weights = observation_inputs(evidence, mode)
    xyz, valid = triangulate_joints(points, evidence.cameras, weights)
    if mode in ("predicted", "reference"):
        other = evidence.reference_xy if mode == "predicted" else evidence.predicted_xy
        _, other_valid = triangulate_joints(other, evidence.cameras, weights)
        valid = valid & other_valid
    return torch.where(valid[..., None], xyz, 0.), valid


def visual_features(evidence, mode):
    """Encode three-dimensional observations using the parent model's scaling."""
    xyz, valid = triangulated_observations(evidence, mode)
    return torch.cat((xyz.clamp(-1., 1.).flatten(1) * 3., valid.to(xyz)), dim=1)


def describe(evidence, features):
    shape = evidence.predicted_confidence.shape
    available = evidence.predicted_confidence >= CONFIDENCE_MIN
    summary = dict(poses=shape[0], views_per_pose=shape[1], labels=shape[2],
                   total_landmark_views=evidence.visible.numel(),
                   framed=int(evidence.framed.sum()),
                   visible=int(evidence.visible.sum()),
                   prediction_confident=int(available.sum()),
                   visually_observable_without_confident_prediction=int((evidence.visible & ~available).sum()),
                   prediction_confident_despite_occlusion=int((evidence.framed & ~evidence.visible & available).sum()))
    common = evidence.visible & available
    difference = torch.linalg.vector_norm(
        (evidence.predicted_xy - evidence.reference_xy) * evidence.predicted_xy.new_tensor(LIFT.IMAGE_SIZE), dim=-1)
    summary["matched_2d_error_in_locator_pixels"] = {
        label: {"observations": int(mask.sum()),
                "mae": float(difference[..., index][mask].mean()) if bool(mask.any()) else None}
        for index, label in enumerate(LABELS) for mask in (common[..., index],)
    }
    summary["triangulation"] = {}
    for mode in MODES:
        xyz, valid = triangulated_observations(evidence, mode)
        error = (xyz - evidence.reference_xyz).norm(dim=-1) * 1000.
        summary["triangulation"][mode] = {
            "valid": int(valid.sum()),
            "total": valid.numel(),
            "clipped_coordinates": int((xyz.abs() > 1.).sum()),
            "mean_mm": float(error[valid].mean()) if valid.any() else None,
            "median_mm": float(error[valid].median()) if valid.any() else None,
            "by_landmark": {
                label: {"valid": int(mask.sum()),
                        "mae_mm": float(error[:, index][mask].mean()) if mask.any() else None}
                for index, label in enumerate(LABELS) for mask in (valid[:, index],)
            },
        }
    torch.testing.assert_close(features["predicted"][:, 30:], features["reference"][:, 30:])
    return summary


def main():
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    cohort_path = HERE / "cohort.json"
    cohort = read(cohort_path)
    if cohort["prepared_sha256"] != digest(PARENT / "prepared.json"):
        raise RuntimeError("The reused dataset changed after the cohort was locked")
    runtime, _, _, _ = engine()
    splits = dict(zip(("train", "val"), training_data(runtime), strict=True))
    masks, features, audits = {}, {}, {}
    for split, data in splits.items():
        locked = cohort["split"][split]
        indices, cameras = locked["indices"], locked["cameras"]
        evidence = build_visibility(data, indices, cameras, template=runtime.body.template,
                                    faces=runtime.body.faces, weights=runtime.body.weights)
        features[split] = {mode: visual_features(evidence, mode) for mode in MODES}
        masks[split] = dict(camera_indices=cameras, indices=indices, labels=list(LABELS),
                            reference_xy=evidence.reference_xy, visible=evidence.visible,
                            predicted_xy=evidence.predicted_xy, predicted_confidence=evidence.predicted_confidence)
        audits[split] = describe(evidence, features[split])
        print(split, "visible", audits[split]["visible"], "/", audits[split]["total_landmark_views"],
              "valid/error_mm", [(m, r["valid"], r["mean_mm"])
                                 for m, r in audits[split]["triangulation"].items()], flush=True)

    out = HERE / "visible_features.pt"
    torch.save({**features, "masks": masks, "cohort_sha256": digest(cohort_path)}, out)
    write(HERE / "visible_audit.json", dict(
        cohort_sha256=digest(cohort_path),
        features_sha256=digest(out),
        source_sha256=digest(Path(__file__).resolve()),
        camera_coordinates="lower locator normalized cropped image XY in [0,1] before visibility mask",
        visibility_policy={"type": "posed body triangle rays plus furniture collision box rays",
                           "target_own_skin_support_threshold": .5,
                           "target_max_depth_m": dict(zip(LABELS, MAX_TARGET_DEPTH_M, strict=True)),
                           "predicted_confidence_threshold": CONFIDENCE_MIN},
        splits=audits,
    ))


if __name__ == "__main__":
    main()
