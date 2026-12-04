"""Native-pixel furniture appearance check for isolated, flat-background reference renders.

A match describes the visible furniture in this pair. It does not estimate camera
intrinsics, extrinsics, the frame time or a registration transform.
"""

import cv2
import numpy as np


def _non_background(frame, palette):
    background = np.zeros(frame.shape[:2], np.uint8)
    for color in palette:
        low = np.maximum(color - 18, 0).astype(np.uint8)
        high = np.minimum(color + 18, 255).astype(np.uint8)
        background |= cv2.inRange(frame, low, high)
    return (background == 0).astype(np.uint8)


def _reference_subject(frame):
    # The room in the controlled render has a floor and a backdrop. Learn their
    # colors only on the frame perimeter, so neither can become a furniture match.
    border = np.concatenate([frame[0], frame[-1], frame[:, 0], frame[:, -1]])
    _, inverse, counts = np.unique(border // 16, axis=0, return_inverse=True,
                                      return_counts=True)
    order = np.argsort(-counts)
    palette = [np.median(border[inverse == i], axis=0).astype(int) for i in order[:6]
               if counts[i] >= 0.025 * len(border)]
    if not palette or _non_background(border[None], palette).mean() > 0.05:
        return None
    h, w = frame.shape[:2]
    raw = _non_background(frame, palette)
    # Rendered legs and rails can be separated by a few pixels. Close only for
    # component identification; measure the original silhouette below.
    linked = cv2.morphologyEx(raw, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(linked)
    candidates = []
    for i in range(1, count):
        x, y, width, height, area = stats[i]
        if area < max(50, 0.0004 * h * w):
            continue
        if x < 1 or y < 1 or x + width >= w or y + height >= h:
            return None
        candidates.append((int(area), i))
    candidates.sort(reverse=True)
    if not candidates or (len(candidates) > 1 and candidates[1][0] > 0.12 * candidates[0][0]):
        return None
    area, index = candidates[0]
    x, y, width, height, _ = (int(v) for v in stats[index])
    if area > 0.70 * h * w or min(width, height) < 12:
        return None
    return raw & (labels == index), (x, y, width, height), palette


def _edge(mask):
    return (mask != 0) & (cv2.erode(mask, np.ones((3, 3), np.uint8)) == 0)


def _distances(edge, query):
    distance = cv2.distanceTransform((~edge).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    return distance[query]


def inspect_alignment(empty_bgr, generated_bgr, person_box=None):
    """Inspect the identity pixel mapping. The optional person's box is pixel xyxy."""
    report = dict(status="insufficient_evidence", reason="missing_or_invalid_frame",
                  reference_bbox_xyxy_px=None, reference_edge_pixels=0, visible_edge_pixels=0,
                  matched_edge_pixels=0, visible_reference_fraction=0.0, occupied_grid_cells=0,
                  edge_error_p90_px=None, edge_recall=None, edge_precision=None,
                  silhouette_iou=None, color_agreement_fraction=None, worst_cell_recall=None,
                  mirrored_reference_iou=None)
    for frame in (empty_bgr, generated_bgr):
        if (not isinstance(frame, np.ndarray) or frame.ndim != 3 or frame.shape[2] != 3
                or frame.dtype != np.uint8 or min(frame.shape[:2]) < 12):
            return report
    if generated_bgr.shape != empty_bgr.shape:
        return dict(report, status="mismatch", reason="different_frame_dimensions")
    h, w = empty_bgr.shape[:2]
    allowed = np.ones((h, w), bool)
    if person_box is not None:
        box = np.asarray(person_box, dtype=float)
        if (box.shape != (4,) or not np.isfinite(box).all() or (box[2:] <= box[:2]).any()
                or box[0] >= w or box[1] >= h or box[2] <= 0 or box[3] <= 0):
            return dict(report, reason="invalid_person_box")
        pad = max(2, int(np.ceil(0.004 * min(h, w))))
        left, top = np.maximum(0, np.floor(box[:2]).astype(int) - pad)
        right, bottom = np.minimum([w, h], np.ceil(box[2:]).astype(int) + pad + 1)
        allowed[top:bottom, left:right] = False

    subject = _reference_subject(empty_bgr)
    if subject is None:
        return dict(report, reason="no_single_isolated_reference_subject")
    reference, (x, y, width, height), palette = subject
    report["reference_bbox_xyxy_px"] = [x, y, x + width, y + height]
    margin = max(8, round(0.2 * max(width, height)))
    x0, y0 = max(0, x - margin), max(0, y - margin)
    region = np.s_[y0:min(h, y + height + margin), x0:min(w, x + width + margin)]
    allowed = allowed[region]
    reflected = reference[:, ::-1][region].astype(bool) & allowed
    reference = reference[region]
    foreground = reference.astype(bool) & allowed
    ref_edge = _edge(reference)
    visible_edges = ref_edge & allowed
    n_edges = int(visible_edges.sum())
    report["reference_edge_pixels"] = int(ref_edge.sum())
    report["visible_edge_pixels"] = n_edges
    report["visible_reference_fraction"] = float(foreground.sum() / reference.sum())
    rows, cols = np.nonzero(visible_edges)
    cells = (3 * (cols + x0 - x) // width) + 3 * (3 * (rows + y0 - y) // height)
    cell_counts = np.bincount(cells, minlength=9)
    populated = cell_counts >= max(5, n_edges * 0.025)
    report["occupied_grid_cells"] = int(populated.sum())
    if (n_edges < max(24, ref_edge.sum() * 0.18) or report["visible_reference_fraction"] < 0.15
            or populated.sum() < 3 or np.ptp(cols) < 0.15 * width or np.ptp(rows) < 0.18 * height):
        return dict(report, reason="too_little_distributed_unoccluded_furniture")

    observed = _non_background(generated_bgr[region], palette)
    observed_edges = _edge(observed) & allowed
    observed_foreground = observed.astype(bool) & allowed
    intersection = foreground & observed_foreground
    report["silhouette_iou"] = float(intersection.sum() / (foreground | observed_foreground).sum())
    report["mirrored_reference_iou"] = float((reflected & foreground).sum() / (reflected | foreground).sum())
    if not np.any(observed_edges) or not np.any(intersection):
        return dict(report, status="mismatch", reason="missing_expected_furniture")

    forward = _distances(observed_edges, visible_edges)
    backward = _distances(visible_edges, observed_edges)
    tolerance_px = max(1.5, 0.003 * min(w, h))
    matches = forward <= tolerance_px
    report["edge_tolerance_px"] = tolerance_px
    report["matched_edge_pixels"] = int(matches.sum())
    report["edge_error_p90_px"] = float(max(np.percentile(forward, 90), np.percentile(backward, 90)))
    report["edge_recall"] = float(matches.mean())
    report["edge_precision"] = float(np.mean(backward <= tolerance_px))
    cell_matches = np.bincount(cells, weights=matches.astype(float), minlength=9)
    report["worst_cell_recall"] = float(np.min(cell_matches[populated] / cell_counts[populated]))
    difference = cv2.absdiff(empty_bgr[region], generated_bgr[region]).max(axis=2)
    report["color_agreement_fraction"] = float(np.mean(difference[intersection] <= 36))
    if (report["edge_error_p90_px"] > tolerance_px or report["silhouette_iou"] < 0.80
            or report["color_agreement_fraction"] < 0.80 or report["worst_cell_recall"] < 0.65):
        return dict(report, status="mismatch", reason="visible_furniture_disagrees")
    if report["mirrored_reference_iou"] >= 0.97:
        return dict(report, reason="visible_silhouette_is_mirror_ambiguous")
    return dict(report, status="consistent", reason="distributed_furniture_edges_and_appearance_agree")
