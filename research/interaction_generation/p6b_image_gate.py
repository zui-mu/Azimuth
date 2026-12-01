"""Foreground-aware, appearance-independent gate for the P6B table slice."""

import cv2
import numpy as np

from .image_cad_gate import MAX_GLOBAL_EDGE_PX, MAX_LOCAL_EDGE_PX, MIN_IOU


def _distance(mask):
    if not mask.any():
        return np.full(mask.shape, np.inf)
    return cv2.distanceTransform((~mask).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)


def _shell(mask):
    return mask & ~cv2.erode(mask.astype(np.uint8), None).astype(bool)


def foreground(rgb, empty_rgb, detection):
    """Segment the RGB person from pose scribbles; leave unavailable readout unknown."""
    if detection is None:
        return None
    points, scores, box = detection
    h, w = rgb.shape[:2]
    x0, y0, x1, y1 = np.rint(box).astype(int)
    pad = max(8, round((y1-y0)*.09))
    x0, y0, x1, y1 = max(1, x0-pad), max(1, y0-pad), min(w-1, x1+pad), min(h-1, y1+pad)
    if x1-x0 < 15 or y1-y0 < 20:
        return None
    same = np.max(np.abs(rgb.astype(np.int16)-empty_rgb.astype(np.int16)), axis=2) <= 4
    trusted = same.mean() >= .55
    flags = np.zeros((h,w), np.uint8)
    flags[y0:y1, x0:x1] = cv2.GC_PR_FGD
    if trusted:
        flags[same] = cv2.GC_BGD
    lines = np.zeros((h,w), np.uint8)
    edges = ((5,6),(5,11),(6,12),(11,12),(5,7),(7,9),(6,8),(8,10),
             (11,13),(13,15),(12,14),(14,16),(0,5),(0,6))
    for a,b in edges:
        if min(scores[a], scores[b]) >= .4:
            cv2.line(lines, tuple(np.rint(points[a]).astype(int)),
                     tuple(np.rint(points[b]).astype(int)), 1, max(3, (y1-y0)//45))
    marked = (lines > 0) & (flags != cv2.GC_BGD)
    if marked.sum() < 15:
        return None
    flags[marked] = cv2.GC_FGD
    cv2.grabCut(rgb, flags, None, np.zeros((1,65)), np.zeros((1,65)), 2, cv2.GC_INIT_WITH_MASK)
    person = (flags & 1) > 0
    if trusted:
        # The registered unchanged pixels support background, independently of CAD material.
        person &= ~same
    return person


def measure(rgb, expected, interaction_rim, occluded):
    """Measure visible furniture silhouette and separately the finite projected contact rim."""
    if rgb.shape != (*expected.shape, 3) or interaction_rim.shape != expected.shape:
        raise ValueError('Image and calibrated gate pixel frames differ.')
    if occluded is None:
        return dict(status='insufficient_evidence', reasons=['person_foreground_unavailable'],
                    global_metrics=None, local=None)
    if occluded.shape != expected.shape:
        raise ValueError('Person mask and calibrated gate pixel frames differ.')
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(float)
    border = np.concatenate((lab[:5].reshape(-1,3), lab[-5:].reshape(-1,3),
                             lab[:, :5].reshape(-1,3), lab[:, -5:].reshape(-1,3)))
    center = np.median(border, axis=0)
    noise = float(np.quantile(np.linalg.norm(border-center, axis=1), .90))
    if noise > 26.:
        return dict(status='insufficient_evidence', reasons=['unresolved_background'],
                    global_metrics=None, local=None)
    observed = np.linalg.norm(lab-center, axis=2) > max(16., 2.5*noise)
    edge_occlusion = cv2.dilate(occluded.astype(np.uint8), None, iterations=3) > 0
    visible = ~edge_occlusion
    union = (observed | expected) & visible
    intersection = (observed & expected) & visible
    ref_edge, found_edge = _shell(expected) & visible, _shell(observed) & visible
    if not (ref_edge.any() and found_edge.any() and union.any()):
        return dict(status='insufficient_evidence', reasons=['furniture_outline_unavailable'],
                    global_metrics=None, local=None)
    symmetric = .5*(_distance(found_edge)[ref_edge].mean()+_distance(ref_edge)[found_edge].mean())
    metrics = dict(iou=float(intersection.sum()/union.sum()), symmetric_edge_px=float(symmetric),
                   expected_outline_pixels=int(ref_edge.sum()))
    local_pixels = interaction_rim & visible
    coverage = local_pixels.sum()/max(1, interaction_rim.sum())
    local = dict(visible_fraction=float(coverage), visible_pixels=int(local_pixels.sum()),
                 median_edge_px=None, mean_edge_px=None)
    if metrics['iou'] < MIN_IOU or symmetric > MAX_GLOBAL_EDGE_PX:
        return dict(status='reject', reasons=['global_silhouette_mismatch'], global_metrics=metrics, local=local)
    if coverage < .30 or local_pixels.sum() < 32:
        return dict(status='insufficient_evidence', reasons=['interaction_rim_occluded'],
                    global_metrics=metrics, local=local)
    # Match RGB intensity or chroma transitions without assuming a colour for the original CAD.
    image_edges = np.zeros(expected.shape, bool)
    for channel in cv2.split(lab.astype(np.uint8)):
        image_edges |= cv2.Canny(channel, 20, 48) > 0
    image_edges &= visible
    distances = _distance(image_edges)[local_pixels]
    if not np.isfinite(distances).all():
        return dict(status='insufficient_evidence', reasons=['interaction_edges_unresolved'],
                    global_metrics=metrics, local=local)
    med, mean = np.median(distances), np.mean(distances)
    local.update(median_edge_px=float(med), mean_edge_px=float(mean))
    passed = med <= MAX_LOCAL_EDGE_PX and mean <= MAX_LOCAL_EDGE_PX
    return dict(status='pass' if passed else 'reject',
                reasons=[] if passed else ['interaction_rim_mismatch'], global_metrics=metrics, local=local)
