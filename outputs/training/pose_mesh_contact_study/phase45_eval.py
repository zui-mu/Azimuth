"""Evaluate full Azimuth meshes in the chair frame."""

import numpy as np
import torch

from azimuth.collision import assess_mesh


_PENETRATION_TOLERANCE_MM = .1
_CONTACT_MAX_MM = 5.


def _mean(values):
    return float(np.mean(values)) if len(values) else None


def _is_contact(gap):
    return gap is not None and -_PENETRATION_TOLERANCE_MM <= gap <= _CONTACT_MAX_MM


def _contact_sites(predicted, reference):
    for side in ("left", "right"):
        yield ("seat", side, predicted["seat_gap_mm"][side], reference["seat_gap_mm"][side])
        for region in ("heel", "forefoot"):
            yield ("feet", f"{side}_{region}",
                   predicted["feet_gap_mm"][side][region], reference["feet_gap_mm"][side][region])


def _score_contact(sites):
    pairs = [(estimate, target) for _, _, estimate, target in sites if _is_contact(target)]
    observed = [(estimate, target) for estimate, target in pairs if estimate is not None]
    estimates = [estimate for estimate, _ in observed]
    contacting = sum(_is_contact(estimate) for estimate in estimates)
    return {
        "true_contact_count": len(pairs),
        "observed_predicted_gap_count": len(observed),
        "missing_predicted_gap_count": len(pairs) - len(observed),
        "predicted_contact_count": contacting,
        "contact_recall": contacting / len(pairs) if pairs else None,
        "gap_mae_observed_mm": _mean([abs(estimate - target) for estimate, target in observed]),
        "mean_signed_observed_gap_mm": _mean(estimates),
        "mean_positive_observed_gap_mm": _mean([max(0., estimate) for estimate in estimates]),
        "mean_observed_penetration_mm": _mean([max(0., -estimate) for estimate in estimates]),
        "floating_count": sum(estimate > _CONTACT_MAX_MM for estimate in estimates),
        "penetrating_count": sum(estimate < -_PENETRATION_TOLERANCE_MM for estimate in estimates),
        "predicted_contact_on_true_noncontact_count": sum(
            _is_contact(estimate) and not _is_contact(target) for _, _, estimate, target in sites),
    }


def contact_details(predicted, reference):
    """Score reference contacts with explicit missing seat-footprint accounting."""
    sites = list(_contact_sites(predicted, reference))
    return {group: _score_contact([site for site in sites if site[0] == group])
            for group in ("seat", "feet")}


@torch.no_grad()
def mesh_metrics(body, chair, q, t, ref_q, ref_t, pose_ids, triples):
    """Score flattened triplet-major poses and corresponding full SMPL-X meshes.

    Reference tensors can contain one pose per ID or one pose per prediction.
    Positive seat/foot gaps indicate clearance and negative gaps penetration.
    """
    poses = list(pose_ids)
    groups = [list(triple) for triple in triples]
    count = len(poses) * len(groups)
    if (not count or len(set(poses)) != len(poses)
            or any(len(triple) != 3 or len(set(triple)) != 3 for triple in groups)):
        raise ValueError("Expected distinct pose IDs and triples with three distinct cameras")
    options = {"device": body.template.device, "dtype": body.template.dtype}
    q, t, ref_q, ref_t = (torch.as_tensor(value, **options) for value in (q, t, ref_q, ref_t))
    if q.shape != (count, 55, 3) or t.shape != (count, 3):
        raise ValueError("Expected one predicted 55x3 pose and 3-vector per triplet and pose ID")
    if (ref_q.ndim != 3 or ref_q.shape[0] not in (count, len(poses)) or ref_q.shape[1:] != (55, 3)
            or ref_t.shape != (ref_q.shape[0], 3)):
        raise ValueError("Expected one reference per pose ID or per prediction")
    if not all(torch.isfinite(value).all().item() for value in (q, t, ref_q, ref_t)):
        raise ValueError("Expected finite pose parameters")

    cases = []
    contacts = {"seat": [], "feet": []}
    reference_cache = {}
    for row in range(count):
        triplet_index, pose_index = divmod(row, len(poses))
        ref_index = pose_index if ref_q.shape[0] == len(poses) else row
        cache_key = (ref_q[ref_index].cpu().numpy().tobytes(), ref_t[ref_index].cpu().numpy().tobytes())
        if cache_key not in reference_cache:
            vertices, _ = body(ref_q[ref_index], ref_t[ref_index])
            vertices = vertices.cpu().numpy()
            reference_cache[cache_key] = vertices, assess_mesh(vertices, body.faces, chair, body.template)
        reference_verts, reference_report = reference_cache[cache_key]
        vertices, _ = body(q[row], t[row])
        vertices = vertices.cpu().numpy()
        report = assess_mesh(vertices, body.faces, chair, body.template)
        for site in _contact_sites(report, reference_report):
            contacts[site[0]].append(site)
        triangle_count = sum(report["intersecting_triangles_by_component"].values())
        enclosed_count = len(report["components_enclosed_by_human_mesh"])
        cases.append({
            "pose_id": poses[pose_index], "camera_ids": groups[triplet_index],
            "mesh_mpvpe_mm": 1000 * float(np.linalg.norm(vertices - reference_verts, axis=1).mean()),
            "chair_intersection": bool(triangle_count or enclosed_count),
            "chair_intersecting_triangles": triangle_count,
            "chair_enclosed_components": enclosed_count,
            "contact": contact_details(report, reference_report),
            "predicted_mesh": report, "reference_mesh": reference_report,
        })
    chair_depth = [case["predicted_mesh"]["maximum_sampled_penetration_mm"] for case in cases]
    ground_depth = [case["predicted_mesh"]["ground_penetration_mm"] for case in cases]
    summary = {
        "cases": len(cases),
        "mesh_mpvpe_mm": _mean([case["mesh_mpvpe_mm"] for case in cases]),
        "chair_intersection_cases": sum(case["chair_intersection"] for case in cases),
        "chair_triangle_hit_cases": sum(case["chair_intersecting_triangles"] > 0 for case in cases),
        "chair_enclosure_cases": sum(case["chair_enclosed_components"] > 0 for case in cases),
        "chair_intersecting_triangles": sum(case["chair_intersecting_triangles"] for case in cases),
        "chair_triangle_count_scope": "sum of triangle-box intersections over components and cases",
        "chair_triangle_inset_tolerance_mm": cases[0]["predicted_mesh"]["triangle_inset_tolerance_mm"],
        "chair_sampled_penetration_mean_mm": _mean(chair_depth),
        "chair_sampled_penetration_max_mm": max(chair_depth),
        "ground_penetration_cases_over_0_1_mm": sum(depth > _PENETRATION_TOLERANCE_MM for depth in ground_depth),
        "ground_penetration_mean_mm": _mean(ground_depth),
        "ground_penetration_max_mm": max(ground_depth),
        "contact_gap_interval_mm": [-_PENETRATION_TOLERANCE_MM, _CONTACT_MAX_MM],
        "seat_contact": _score_contact(contacts["seat"]),
        "foot_contact": _score_contact(contacts["feet"]),
    }
    return {"summary": summary, "cases": cases}
